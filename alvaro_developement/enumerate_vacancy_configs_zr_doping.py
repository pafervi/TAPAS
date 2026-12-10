#!/usr/bin/env python3
"""
Symmetry-aware enumeration of oxygen-vacancy / Ce3+ configurations in CeO2 slabs.

This tool builds the set of symmetry-inequivalent configurations obtained by
removing `nvac` oxygen atoms from a CeO2 slab and placing the resulting 2*nvac
reduced cerium cations (Ce3+) on candidate Ce sites around the vacancies. Ce3+
sites are written as lanthanum (La) in the output POSCARs: La is an isovalent,
similarly sized trivalent proxy that imprints the correct polaronic lattice
distortion during a force-field (e.g. MACE) pre-relaxation, without requiring a
DFT description of the localized 4f electron. La is substituted back to Ce
before the final DFT (PBE+U) step.

Scientific context
------------------
The slab is a free-standing CeO2(111) model (no fixed bottom layers, cell shape
free under ISIF=4) used to study how O vacancies and their associated Ce3+
polarons distribute as a function of depth (surface vs subsurface vs bulk-like
inner layers) and reduction degree (1 to 4 vacancies). Because the model goes
beyond thin fixed-bottom slabs, no NNN (next-nearest-neighbour) Ce3+ preference
is imposed a priori; by default both NN and NNN Ce sites are allowed and DFT
decides the localization.

Key design choices
-------------------
* Layers are defined on the OXYGEN sublattice (14 O layers for a 7-Ce-layer
  slab); vacancies live on O sites, so depth is parameterized by O layer.
* "NN" and "NNN" are the first and second Ce coordination shells of a vacancy,
  bounded by --r-nn and --r-nnn. Sites beyond --r-nnn are never candidates.
* Exact symmetry deduplication via spglib: two configurations are merged only
  if a real symmetry operation of the pristine host maps one onto the other.
  Vacancy-only combinations are deduplicated first (so mirror-equivalent depths
  are not double-counted), then Ce3+ distributions within each class.
* For higher vacancy counts the Ce3+ distribution space is combinatorially huge,
  so Ce3+ placements are SAMPLED (stratified by pair_type = number of NN vs NNN
  Ce3+) rather than enumerated exhaustively. Sampling is reproducible (--seed).

Robustness features
-------------------
* Input validation: species present, vacuum gap in z, automatic re-centering if
  the slab crosses the cell boundary, radius sanity, layer-key typo detection.
* Adaptive layer detection from z-gaps (not a fixed chained tolerance).
* Auto-suggested r_nn / r_nnn from the real Ce-O distance distribution, plus a
  per-site coordination check (3 or 4 Ce NN expected in fluorite); aborts on bad
  radii unless --force.
* Stable cross-session hashing (sha1, not Python's randomized hash()).
* Written Ce3+ (La) indices are verified by re-reading the POSCAR and matching
  coordinates (robust to ASE's sort=True reordering).
* Composition of every written POSCAR is verified; constraints are preserved.
* Full provenance (command line, library versions, date) in summary.csv and in
  each per-configuration config_info.txt.

Zr Doping features
---------------
* To study CeO2_Doping structures (with Zr).
* Combinations take into account the new non-symmetry due to Zr atoms on the structure.
* The script could be universalized for different dopants, but this version is specific
for non-reducible metals (Zr is not going to be substitued with La-atoms, never) Zr
atoms on ZrCeOx systems are on Zr+4 state always, so only Ce+4 is reduced to Ce+3.

Per-configuration outputs
--------------------------
* POSCAR            : structure with O removed and Ce3+ written as La.
* config_info.txt   : human-readable provenance, vacancy/Ce3+ indices and
                      coordinates, shell pools, verified La indices, post-DFT
                      checklist.
* vacancy_tracking.csv : machine-readable table with the exact fractional and
                      Cartesian coordinates (in the ORIGINAL slab) of each removed
                      O and each Ce3+, for post-relaxation migration analysis.

Global output
-------------
* summary.csv : one row per configuration with provenance header, used to feed
                the master traceability manifest.

Usage
-----
  python enumerate_vacancy_configs.py POSCAR_slab --nvac 1 --mode all \
      --vac-layers surf,subsurf,inner --ce3-shell both \
      --r-nn 2.6 --r-nnn 4.8 --symprec 0.01 --out 1vac_la_ce

  # higher vacancy counts: sample ~10 Ce3+ distributions per vacancy set,
  # restrict to physically reasonable vacancy sets:
  python enumerate_vacancy_configs.py POSCAR_slab --nvac 3 --mode all \
      --vac-layers surf,subsurf,inner --ce3-shell both \
      --min-vac-dist 3.5 --max-bonds-lost 1 --max-ce3-combos 10 \
      --r-nn 2.6 --r-nnn 4.8 --symprec 0.01 --seed 42 --out 3vac_la
"""

import argparse
import datetime
import hashlib
import itertools
import os
import sys

import numpy as np
from ase.io import read, write
from ase.geometry import get_distances

try:
    import spglib
    HAVE_SPGLIB = True
except ImportError:
    HAVE_SPGLIB = False

# Layer-group keywords accepted by --vac-layers. Internally O layers are tagged
# surf_{top,bottom}, subsurf_{top,bottom} and inner_{N}; these keys select them.
VALID_LAYER_KEYS = {"surf", "subsurf", "inner"}


def die(msg):
    """Print an error and abort (used for unrecoverable input/consistency errors)."""
    print(f"\n[ERROR] {msg}")
    sys.exit(1)


def warn(msg):
    """Print a non-fatal warning (indented to stand out in the run log)."""
    print(f"  [AVISO] {msg}")


def stable_hash(obj):
    """Deterministic 16-hex-char sha1 of repr(obj).

    Used as the canonical-configuration key. Unlike Python's built-in hash(),
    sha1 is stable across interpreter sessions, so configuration identities and
    --seed reproducibility hold between separate runs.
    """
    return hashlib.sha1(repr(obj).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------
# 1. Validacion y preparacion del slab
# ----------------------------------------------------------------------

def validate_and_center(atoms):
    """Validate that `atoms` is a CeO2 slab with a vacuum gap along z, and shift
    it so the vacuum sits at the cell boundary (z=0/z=c).

    Re-centering matters because layer detection and the top/bottom mirror rely
    on the slab being contiguous in z; a slab that wraps across the periodic
    boundary would be split into spurious layers. The largest cyclic gap in the
    z coordinate is taken as the vacuum and moved to the cell edge.

    Returns
    -------
    atoms : Atoms
        A re-centered copy (original is not modified).
    vacuum : float
        Detected vacuum thickness in Angstrom.
    """
    syms = set(atoms.get_chemical_symbols())
    if "Ce" not in syms or "O" not in syms:
        die(f"El POSCAR debe contener Ce y O; contiene {sorted(syms)}")
    extra = syms - {"Ce", "Zr", "O", "La"}
    if extra:
        warn(f"especies inesperadas en el slab: {sorted(extra)} (se ignoran para vacantes/Ce3+)")

    c = atoms.cell[2, 2]
    # The model assumes the surface normal is ~z. Warn (don't abort) if the cell
    # is not perfectly orthogonal, since slabs are often slightly tilted.
    if abs(atoms.cell[2, 0]) > 1e-6 or abs(atoms.cell[2, 1]) > 1e-6 \
            or abs(atoms.cell[0, 2]) > 1e-6 or abs(atoms.cell[1, 2]) > 1e-6:
        warn("el eje c no es ortogonal al plano ab; se asume normal ~z igualmente")

    # Largest cyclic gap in z = vacuum region.
    z = np.sort(atoms.positions[:, 2] % c)
    gaps = np.diff(np.append(z, z[0] + c))
    imax = int(gaps.argmax())
    vacuum = float(gaps[imax])
    if vacuum < 6.0:
        die(f"No se detecta vacio claro en z (hueco maximo {vacuum:.2f} A < 6 A). "
            "Esto no parece un slab, o el vacio no esta en z.")

    # Shift so the centre of the vacuum lands on the cell edge.
    gap_start = z[imax]
    shift = -(gap_start + vacuum / 2.0)
    atoms = atoms.copy()
    atoms.positions[:, 2] = (atoms.positions[:, 2] + shift) % c
    if abs(shift % c) > 1e-6:
        print(f"  Slab re-centrado en z (desplazamiento {shift % c:.3f} A) para que el vacio quede en los bordes de celda.")
    return atoms, vacuum


# ----------------------------------------------------------------------
# 2. Capas de O por deteccion de saltos
# ----------------------------------------------------------------------

def classify_o_layers(atoms, layer_tol=None):
    """Group O atoms into atomic layers by detecting gaps in their z coordinate.

    If `layer_tol` is None the threshold is chosen adaptively: O atoms are sorted
    by z, consecutive separations are computed, and the threshold is placed at the
    largest jump in the sorted list of separations (i.e. the natural divide
    between "same plane" and "different plane" spacings). This avoids a brittle
    fixed tolerance.

    Layer tags encode position relative to BOTH surfaces:
      - outermost layers      -> surf_top / surf_bottom
      - second-outermost       -> subsurf_top / subsurf_bottom
      - everything in between  -> inner_{layer_index}

    Returns
    -------
    info : dict[int, tuple[int, str]]
        Maps each O atom index to (layer_index, tag).
    layers : list[list[int]]
        List of layers, each a list of O atom indices, ordered by increasing z.
    """
    o_idx = np.array([a.index for a in atoms if a.symbol == "O"])
    zs = atoms.positions[o_idx, 2]
    order = np.argsort(zs)
    zs_sorted = zs[order]
    dz = np.diff(zs_sorted)

    if layer_tol is None:
        nz = np.sort(dz)
        if len(nz) == 0:
            die("Solo hay una posicion de O; no es un slab valido.")
        # Largest relative jump in the sorted separations = layer divide.
        jumps = np.diff(nz)
        if nz[-1] < 0.15:
            die("Todas las separaciones z entre O son < 0.15 A; no se distinguen capas.")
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
    if n < 4:
        warn(f"solo se detectan {n} capas de O; las etiquetas surf/subsurf pueden no tener sentido")
    sizes = {len(l) for l in layers}
    if len(sizes) > 1:
        warn(f"capas de O con tamanos distintos {sorted(sizes)}: posible terminacion "
             "irregular o umbral de capa mal calibrado. REVISAR el informe de capas.")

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

    # Report the detected layering so the user can sanity-check it.
    print(f"  Capas de O detectadas: {n} (umbral de separacion {layer_tol:.3f} A)")
    for li, lay in enumerate(layers):
        zmean = float(np.mean(atoms.positions[lay, 2]))
        print(f"    capa {li:2d}  z={zmean:8.3f} A  n_O={len(lay):3d}  tag={info[lay[0]][1]}")
    return info, layers


# ----------------------------------------------------------------------
# 3. Esferas NN / NNN con calibracion y chequeo de coordinacion
# ----------------------------------------------------------------------

def suggest_radii(atoms):
    """Suggest r_nn and r_nnn from the actual Ce-O distance distribution.

    The first large gap after the first coordination shell (~2.3-2.5 A in
    fluorite) defines r_nn; the next gap defines r_nnn. Returned values are only
    suggestions printed to the user; explicit --r-nn/--r-nnn override them.
    """
    ce = [a.index for a in atoms if a.symbol in ("Ce", "Zr")]
    o = [a.index for a in atoms if a.symbol == "O"]
    _, D = get_distances(atoms.positions[o], atoms.positions[ce],
                         cell=atoms.cell, pbc=atoms.pbc)
    d = np.sort(D[D < 6.5])
    gaps = np.diff(d)
    cand = np.where((d[:-1] > 2.0) & (gaps > 0.3))[0]
    r_nn = float(d[cand[0]] + gaps[cand[0]] / 2.0) if len(cand) else 2.7
    cand2 = np.where((d[:-1] > r_nn + 1.0) & (gaps > 0.2))[0]
    r_nnn = float(d[cand2[0]] + gaps[cand2[0]] / 2.0) if len(cand2) else r_nn + 2.2
    return round(r_nn, 2), round(r_nnn, 2)


def coordination_check(atoms, allowed_o, r_nn, force=False):
    """Sanity-check that each candidate O has a fluorite-like Ce coordination.

    In CeO2 every O is tetrahedrally coordinated by 4 Ce in the bulk (3 at the
    surface). A count outside {3,4} usually means r_nn is mis-set, which would
    corrupt the NN/NNN pools. Aborts with a suggested radius unless --force.

    Returns
    -------
    coord : dict[int, int]
        O index -> number of Ce within r_nn.
    """
    ce_idx = np.array([a.index for a in atoms if a.symbol in ("Ce", "Zr")])
    bad = []
    coord = {}
    for o in allowed_o:
        d = atoms.get_distances(o, ce_idx, mic=True)
        nnn = int((d < r_nn).sum())
        coord[o] = nnn
        if nnn not in (3, 4):
            bad.append((o, nnn))
    if bad:
        msg = (f"{len(bad)} sitios de O tienen coordinacion Ce anomala con r_nn dado "
               f"(ejemplos: {bad[:5]}). En fluorita se esperan 3 (superficie) o 4 (interior).")
        if force:
            warn(msg + " Se continua por --force.")
        else:
            r1, r2 = suggest_radii(atoms)
            die(msg + f"\nRadios sugeridos para este slab: --r-nn {r1} --r-nnn {r2}. "
                      "Usa --force para continuar igualmente.")
    return coord


def shells_for_vacancy(atoms, o_index, r_nn, r_nnn):
    """Return (nn, nnn): Ce indices in the first and second coordination shells
    of the oxygen at `o_index`, using minimum-image distances. Ce beyond r_nnn
    are excluded by construction (never Ce3+ candidates)."""
    ce_idx = np.array([a.index for a in atoms if a.symbol == "Ce"])
    d = atoms.get_distances(o_index, ce_idx, mic=True)
    nn = ce_idx[d < r_nn].tolist()
    nnn = ce_idx[(d >= r_nn) & (d < r_nnn)].tolist()
    return nn, nnn


# ----------------------------------------------------------------------
# 4. Deduplicacion exacta por simetria del host (spglib)
# ----------------------------------------------------------------------

def symmetry_permutations(atoms, symprec):
    """Build the index permutations induced by the pristine slab's symmetry ops.

    Each spglib symmetry operation (rotation R, translation t) is applied to the
    fractional coordinates and matched back to the original atoms (minimum image)
    to produce a permutation of atom indices. The set of permutations includes
    the lateral supercell translations and, if the slab is mirror-symmetric, the
    top<->bottom flip. These permutations are the group used to deduplicate
    configurations exactly.

    Returns a list of integer permutation arrays, or None if spglib is missing
    or finds nothing usable (caller then falls back to a distance fingerprint).
    """
    if not HAVE_SPGLIB:
        return None
    numbers = atoms.get_atomic_numbers()
    frac = atoms.get_scaled_positions(wrap=True)
    cell = (atoms.cell.array, frac, numbers)
    sym = spglib.get_symmetry(cell, symprec=symprec)
    if sym is None:
        warn("spglib no encontro simetria; se usara fallback de huellas")
        return None
    perms = []
    L = atoms.cell.array
    for R, t in zip(sym["rotations"], sym["translations"]):
        new = (frac @ R.T + t) % 1.0
        # Match each transformed position to an original atom (minimum image).
        perm = np.full(len(atoms), -1, dtype=int)
        ok = True
        for i in range(len(atoms)):
            delta = frac - new[i]
            delta -= np.round(delta)
            dcart = np.linalg.norm(delta @ L, axis=1)
            j = int(dcart.argmin())
            # reject if no atom matches closely or species differ
            if dcart[j] > max(symprec * 10, 1e-3) or numbers[j] != numbers[i]:
                ok = False
                break
            perm[i] = j
        # keep only true bijections
        if ok and len(set(perm.tolist())) == len(atoms):
            perms.append(perm)
    if not perms:
        warn("ninguna operacion de simetria pudo mapearse a una permutacion; fallback a huellas")
        return None
    print(f"  Operaciones de simetria del host utilizables: {len(perms)}")

    # Diagnostic: does any operation map the topmost atom to the bottom half?
    # If so the two slab faces are equivalent and will be merged (mirror-folding
    # of depths). If not, faces are enumerated separately (safe but doubles count).
    z = atoms.positions[:, 2]
    i_top = int(z.argmax())
    has_flip = any(z[p[i_top]] < z.mean() for p in perms)
    if has_flip:
        print("  Simetria top<->bottom DETECTADA: las dos caras del slab se fusionaran.")
    else:
        warn("NO se encontro ninguna operacion que mapee top<->bottom con este symprec. "
             "Las dos caras se enumeraran POR SEPARADO (seguro pero duplica configs). "
             "Si tu slab deberia ser simetrico (las energias MACE de pares espejo salen "
             "degeneradas), prueba --symprec 0.01 o 0.05 y compara el recuento.")
    return perms


def canonical_label(vac, ce3, perms):
    """Canonical key of a configuration: the lexicographic minimum, over all
    symmetry operations, of (sorted vacancy indices, sorted Ce3+ indices).

    Two configurations related by any host symmetry operation map to the same
    canonical label, so hashing this label deduplicates them exactly.
    """
    best = None
    for p in perms:
        lab = (tuple(sorted(int(p[v]) for v in vac)),
               tuple(sorted(int(p[c]) for c in ce3)))
        if best is None or lab < best:
            best = lab
    return best


def fingerprint_fallback(atoms, vac_sites, ce3_sites, ndec=2):
    """Distance + depth fingerprint, used ONLY when spglib is unavailable.

    Builds a rounded, sorted tuple of intra/inter-group distances (vac-vac,
    vac-Ce3+, Ce3+-Ce3+) plus the (min,max) depth of each site from the two
    surfaces. This is an approximate invariant (it can, in rare degenerate
    cases, merge non-equivalent configurations), so exact spglib deduplication
    is strongly preferred.
    """
    pos, cell, pbc = atoms.positions, atoms.cell, atoms.pbc
    z_top, z_bot = pos[:, 2].max(), pos[:, 2].min()
    groups = []
    for A, B in [(vac_sites, vac_sites), (vac_sites, ce3_sites), (ce3_sites, ce3_sites)]:
        if not A or not B:
            groups.append(())
            continue
        _, D = get_distances(pos[list(A)], pos[list(B)], cell=cell, pbc=pbc)
        vals = sorted(round(float(x), ndec) for x in np.unique(np.triu(D, 1)) if x > 1e-6) \
            if A is B else sorted(round(float(x), ndec) for x in D.flatten())
        groups.append(tuple(vals))
    for sites in (vac_sites, ce3_sites):
        depths = sorted(
            (round(min(z_top - pos[s, 2], pos[s, 2] - z_bot), ndec),
             round(max(z_top - pos[s, 2], pos[s, 2] - z_bot), ndec))
            for s in sites)
        groups.append(tuple(depths))
    return tuple(groups)


# ----------------------------------------------------------------------
# 5. Escritura verificada
# ----------------------------------------------------------------------

def write_config(atoms, combo, ce3, cfg_dir):
    """Write the configuration POSCAR (Ce3+ sites as La, vacancy O removed).

    The Ce3+ indices are recovered by re-reading the written POSCAR and matching
    coordinates, because ASE's write(sort=True) reorders atoms; relying on the
    pre-sort indices would silently mislabel the La sites.

    Returns
    -------
    la_written : list[int]
        Indices of the La (Ce3+) atoms in the WRITTEN POSCAR (base 0).
    counts : dict
        Element counts in the written file (for the composition check).
    (n_con_in, n_con_out) : tuple[int, int]
        Number of constrained atoms before/after writing (constraint check).
    """
    new = atoms.copy()
    for c in ce3:
        new[c].symbol = "La"
    ce3_pos = atoms.positions[list(ce3)].copy()
    # delete O vacancies high-index-first so earlier indices stay valid
    del new[[v for v in sorted(combo, reverse=True)]]

    os.makedirs(cfg_dir, exist_ok=True)
    poscar = os.path.join(cfg_dir, "POSCAR")
    write(poscar, new, format="vasp", sort=True, direct=True)

    # Round-trip composition check.
    chk = read(poscar)
    n_ce_exp = sum(1 for a in atoms if a.symbol == "Ce") - len(ce3)
    n_o_exp = sum(1 for a in atoms if a.symbol == "O") - len(combo)
    counts = {s: chk.get_chemical_symbols().count(s) for s in ("Ce", "Zr", "La", "O")}
    if counts["La"] != len(ce3) or counts["Ce"] != n_ce_exp or counts["O"] != n_o_exp:
        die(f"Composicion incorrecta en {poscar}: {counts}, "
            f"esperado Ce={n_ce_exp}, La={len(ce3)}, O={n_o_exp}")

    # La indices in the written file, matched by coordinates (minimum image).
    la_written = []
    for p in ce3_pos:
        _, D = get_distances(p.reshape(1, 3), chk.positions,
                             cell=chk.cell, pbc=chk.pbc)
        j = int(D.argmin())
        if D[0, j] > 1e-4 or chk[j].symbol != "La":
            die(f"Fallo de mapeo de indices La en {poscar}")
        la_written.append(j)

    # Were selective-dynamics constraints preserved?
    n_con_in = sum(len(getattr(c, "index", [])) for c in atoms.constraints)
    n_con_out = sum(len(getattr(c, "index", [])) for c in chk.constraints)
    return sorted(la_written), counts, (n_con_in, n_con_out)


# ----------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------

def main():
    # ------------------------------------------------------------------
    # Command-line interface
    # ------------------------------------------------------------------
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("poscar")
    p.add_argument("--nvac", type=int, default=1)
    p.add_argument("--mode", choices=["same_face", "both_faces", "all"], default="all")
    p.add_argument("--vac-layers", default="surf,subsurf",
                   help="capas de O para vacantes: surf,subsurf,inner (sin espacios)")
    p.add_argument("--r-nn", type=float, default=None,
                   help="radio primera esfera Ce-O (default: autocalibrado)")
    p.add_argument("--r-nnn", type=float, default=None,
                   help="radio segunda esfera (default: autocalibrado)")
    p.add_argument("--ce3-shell", choices=["nn", "nnn", "both", "nnn_pref", "nnn_strict"],
                   default="both",
                   help="esfera(s) donde colocar los Ce3+: nn=solo 1a esfera, "
                        "nnn=solo 2a, both=ambas (el DFT decide), nnn_pref=both pero "
                        "con <=nvac en NN, nnn_strict=solo NNN (0 en NN)")
    p.add_argument("--max-ce3-combos", type=int, default=2000,
                   help="cupo de distribuciones Ce3+ MUESTREADAS por juego de vacantes "
                        "(repartido uniformemente entre estratos de pair_type). "
                        "p.ej. 10 = ~10 distribuciones representativas por juego de vacantes.")
    p.add_argument("--seed", type=int, default=42,
                   help="semilla del muestreo estratificado (reproducibilidad)")
    p.add_argument("--layer-tol", type=float, default=None,
                   help="umbral z para separar capas de O (default: adaptativo)")
    p.add_argument("--symprec", type=float, default=1e-3,
                   help="tolerancia de simetria spglib (subir a 0.01-0.05 si el slab esta prerelajado)")
    p.add_argument("--min-vac-dist", type=float, default=0.0,
                   help="distancia minima vacante-vacante en A (0 = sin filtro)")
    p.add_argument("--max-bonds-lost", type=int, default=None,
                   help="descarta combos donde algun Ce pierda mas de N enlaces Ce-O "
                        "(Ce coordinado a >N vacantes). p.ej. 1 = ningun Ce comparte 2 vacantes.")
    p.add_argument("--face-band", type=float, default=0.5,
                   help="semi-anchura (A) de la franja central neutra en z: los O a "
                        "menos de esta distancia del plano medio no son 'top' ni "
                        "'bottom' (quedan como 'mid'). Afecta a --mode same_face/both_faces.")
    p.add_argument("--dry-run", action="store_true",
                   help="solo contar y escribir summary.csv, sin crear carpetas")
    p.add_argument("--force", action="store_true",
                   help="continuar pese a chequeos de coordinacion fallidos")
    p.add_argument("--out", default="configs_out")
    args = p.parse_args()

    if args.nvac < 1:
        die("--nvac debe ser >= 1")
    keys = [k.strip() for k in args.vac_layers.split(",") if k.strip()]
    bad_keys = [k for k in keys if k not in VALID_LAYER_KEYS]
    if bad_keys:
        die(f"claves de --vac-layers no reconocidas: {bad_keys}. Validas: {sorted(VALID_LAYER_KEYS)}")

    if not os.path.isfile(args.poscar):
        die(f"No existe {args.poscar}")
    atoms = read(args.poscar)
    atoms, vacuum = validate_and_center(atoms)
    print(f"  Slab: {atoms.get_chemical_formula()}  |  vacio detectado: {vacuum:.2f} A")
    if atoms.constraints:
        print(f"  Constraints detectadas en el POSCAR (selective dynamics): se conservaran.")

    # radios
    r1, r2 = suggest_radii(atoms)
    r_nn = args.r_nn if args.r_nn is not None else r1
    r_nnn = args.r_nnn if args.r_nnn is not None else r2
    if r_nn >= r_nnn:
        die(f"r_nn ({r_nn}) debe ser menor que r_nnn ({r_nnn})")
    src = "usuario" if args.r_nn is not None else "autocalibrado"
    print(f"  Radios: r_nn={r_nn} A, r_nnn={r_nnn} A ({src}; sugeridos del slab: {r1}/{r2})")

    info, layers = classify_o_layers(atoms, args.layer_tol)

    # un O es elegible si su etiqueta de capa empieza por alguna clave pedida.
    # surf -> surf_top/surf_bottom; subsurf -> subsurf_*; inner -> inner_N.
    def layer_allowed(tag):
        for k in keys:
            if k == "surf" and tag.startswith("surf"):
                return True
            if k == "subsurf" and tag.startswith("subsurf"):
                return True
            if k == "inner" and tag.startswith("inner"):
                return True
        return False

    allowed = sorted(idx for idx, (li, tag) in info.items() if layer_allowed(tag))
    if not allowed:
        die("Ningun sitio de O elegible con esas --vac-layers")

    coordination_check(atoms, allowed, r_nn, force=args.force)

    # cara por mitad del slab (no por etiqueta), con franja central neutra
    z = atoms.positions[:, 2]
    zmid = (z.max() + z.min()) / 2.0
    band = args.face_band

    def face(idx):
        dz = atoms.positions[idx, 2] - zmid
        return "top" if dz > band else ("bottom" if dz < -band else "mid")

    perms = symmetry_permutations(atoms, args.symprec)
    dedup_method = "simetria_exacta_spglib" if perms else "huella_distancias_profundidad"
    print(f"  Metodo de deduplicacion: {dedup_method}")

    # combinaciones de vacantes
    vac_combos = []
    for combo in itertools.combinations(allowed, args.nvac):
        faces = {face(i) for i in combo}
        if args.mode == "same_face" and len(faces - {"mid"}) > 1:
            continue
        if args.mode == "both_faces" and not {"top", "bottom"} <= faces:
            continue
        if args.min_vac_dist > 0 and len(combo) > 1:
            _, D = get_distances(atoms.positions[list(combo)],
                                 atoms.positions[list(combo)],
                                 cell=atoms.cell, pbc=atoms.pbc)
            iu = np.triu_indices(len(combo), 1)
            if D[iu].min() < args.min_vac_dist:
                continue
        if args.max_bonds_lost is not None and len(combo) > 1:
            lost_count = {}
            bad = False
            for v in combo:
                nn_v, _ = shells_for_vacancy(atoms, v, r_nn, r_nnn)
                for ce in nn_v:
                    lost_count[ce] = lost_count.get(ce, 0) + 1
                    if lost_count[ce] > args.max_bonds_lost:
                        bad = True
                        break
                if bad:
                    break
            if bad:
                continue
        vac_combos.append(combo)

    # Deduplicate the VACANCY SETS by host symmetry first: two sets related by a
    # symmetry operation (e.g. a vacancy and its top/bottom mirror) are the same
    # class, so we process only one canonical representative per class. Doing this
    # BEFORE the Ce3+ sampling is essential: otherwise the random sampling plus the
    # global symmetry dedup would unevenly distribute representatives across mirror
    # -equivalent depths (the combo processed first would hoard the unique configs).
    if perms:
        seen_vac, vac_reps = set(), []
        for combo in vac_combos:
            best = None
            for pm in perms:
                lab = tuple(sorted(int(pm[v]) for v in combo))
                if best is None or lab < best:
                    best = lab
            if best not in seen_vac:
                seen_vac.add(best)
                vac_reps.append(combo)
        n_before = len(vac_combos)
        vac_combos = vac_reps
        print(f"  Combos de vacantes tras dedup por simetria: {len(vac_combos)} "
              f"(de {n_before} brutos)")
    print(f"  O elegibles: {len(allowed)}  |  combinaciones de vacantes ({args.mode}): {len(vac_combos)}")

    provenance = [
        f"# generado: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"# comando: {' '.join(sys.argv)}",
        f"# ase={__import__('ase').__version__} spglib={spglib.__version__ if HAVE_SPGLIB else 'NO'}",
        f"# dedup={dedup_method} symprec={args.symprec}",
        f"# r_nn={r_nn} r_nnn={r_nnn} layer_tol={'auto' if args.layer_tol is None else args.layer_tol}",
        f"# slab_centrado=si vacio={vacuum:.2f}A",
    ]

    os.makedirs(args.out, exist_ok=True)
    rows = provenance + ["config_id,vac_sites,vac_tags,vac_faces,vac_xyz,ce3_sites,ce3_shell_labels,pair_type,dedup_label,truncated"]
    seen, cid = set(), 0

    import time
    _t0 = time.time()
    _n_combos = len(vac_combos)
    _report_every = max(1, _n_combos // 200)  # ~200 actualizaciones

    for _ic, combo in enumerate(vac_combos):
        if _ic % _report_every == 0 or _ic == _n_combos - 1:
            _el = time.time() - _t0
            _rate = (_ic + 1) / _el if _el > 0 else 0
            _eta = (_n_combos - _ic - 1) / _rate if _rate > 0 else 0
            print(f"\r  combos {_ic+1}/{_n_combos} ({100*(_ic+1)/_n_combos:.1f}%)  "
                  f"unicas={cid}  {_rate:.0f} combo/s  ETA {_eta:.0f}s   ",
                  end="", flush=True)
        shell_map, union_nn, union_nnn = {}, set(), set()
        for v in combo:
            nn, nnn = shells_for_vacancy(atoms, v, r_nn, r_nnn)
            shell_map[v] = (set(nn), set(nnn))
            union_nn |= set(nn)
            union_nnn |= set(nnn)
        union_nnn -= union_nn

        if args.ce3_shell == "nn":
            pool = sorted(union_nn)
        elif args.ce3_shell == "nnn":
            pool = sorted(union_nnn)
        else:
            pool = sorted(union_nn | union_nnn)

        n_ce3 = 2 * args.nvac
        if len(pool) < n_ce3:
            warn(f"vacantes {combo}: pool Ce ({len(pool)}) < {n_ce3} Ce3+ requeridos; se omite")
            continue
        n_ce_total = sum(1 for a in atoms if a.symbol == "Ce")
        if len(pool) == n_ce_total:
            warn(f"vacantes {combo}: el pool NN+NNN cubre TODOS los Ce de la celda; "
                 "la celda lateral puede ser pequena para esta concentracion")

        # --- STRATIFIED SAMPLING OF Ce3+ DISTRIBUTIONS (no full enumeration) ---
        #
        # SELECTION CRITERION (the core methodological choice):
        # For this vacancy set, the 2*nvac Ce3+ are placed on Ce sites from the
        # combined NN+NNN pool. The number of placements grows combinatorially, so
        # instead of enumerating them all we SAMPLE them as follows:
        #
        #   1. Stratify by pair_type. A stratum = (n_NN, n_NNN) with
        #      n_NN + n_NNN = n_ce3, i.e. how many Ce3+ sit in NN vs NNN sites.
        #      (e.g. for 2 Ce3+: NN-NN, NN-NNN, NNN-NNN.)
        #   2. Split the budget (--max-ce3-combos) UNIFORMLY across the viable
        #      strata: no pair_type is favoured.
        #   3. Draw at random within each stratum (deterministic per-set seed, so
        #      it is reproducible). If a stratum has fewer placements than its
        #      quota, all of them are taken.
        #
        # WHY UNIFORM, NOT NNN-BIASED: imposing an a-priori NNN preference (valid
        # for thin fixed-bottom slabs) would be circular in this thicker,
        # free-standing model meant to test beyond those references. Sampling is
        # neutral across pair_types; DFT decides the favoured localization. The
        # only physical filter is --max-bonds-lost, applied to vacancy positions,
        # not to Ce3+ placements.
        #
        # NOTE: at 1 vacancy set --max-ce3-combos high enough to exceed the total
        # number of placements -> exhaustive (cheap, and it is the level that
        # validates MACE-La screening). At 2-4 vacancies sampling is necessary and
        # the per-set minimum is the best of the sampled subset, not the global one.
        import random as _random
        # deterministic per-combo seed (stable sha1, NOT Python's randomized hash())
        _combo_seed = int(hashlib.sha1(repr(tuple(sorted(combo))).encode()).hexdigest()[:8], 16)
        _rng = _random.Random(args.seed + _combo_seed)
        nn_pool = sorted(union_nn)
        nnn_pool = sorted(union_nnn)

        # viable strata given the requested ce3_shell policy
        strata = []
        for n_nn in range(0, n_ce3 + 1):
            n_nnn = n_ce3 - n_nn
            if n_nn > len(nn_pool) or n_nnn > len(nnn_pool):
                continue
            if args.ce3_shell == "nn" and n_nnn > 0:
                continue
            if args.ce3_shell == "nnn" and n_nn > 0:
                continue
            if args.ce3_shell == "nnn_pref" and n_nn > args.nvac:
                continue
            if args.ce3_shell == "nnn_strict" and n_nn > 0:
                continue
            strata.append((n_nn, n_nnn))
        if not strata:
            continue

        # cupo uniforme por estrato
        per_stratum = max(1, args.max_ce3_combos // len(strata))

        def sample_stratum(n_nn, n_nnn, k):
            """Return up to k unique Ce3+ placements (n_nn sites from nn_pool,
            n_nnn from nnn_pool), drawn at random without enumerating the full
            space. If the stratum is small (total <= k) all placements are
            enumerated; otherwise random draws are taken (bounded attempts)."""
            import math as _math
            total = _math.comb(len(nn_pool), n_nn) * _math.comb(len(nnn_pool), n_nnn)
            out = set()
            if total <= k:  # pocas: enumerar todas
                for a in itertools.combinations(nn_pool, n_nn):
                    for b in itertools.combinations(nnn_pool, n_nnn):
                        out.add(tuple(sorted(a + b)))
                return out
            tries = 0
            while len(out) < k and tries < k * 20:
                a = tuple(_rng.sample(nn_pool, n_nn)) if n_nn else ()
                b = tuple(_rng.sample(nnn_pool, n_nnn)) if n_nnn else ()
                out.add(tuple(sorted(a + b)))
                tries += 1
            return out

        candidate_ce3 = []
        for (n_nn, n_nnn) in strata:
            candidate_ce3.extend(sample_stratum(n_nn, n_nnn, per_stratum))

        for ce3 in candidate_ce3:
            labels = ["NN" if c in union_nn else "NNN" for c in ce3]
            if perms:
                lab = canonical_label(combo, ce3, perms)
            else:
                lab = fingerprint_fallback(atoms, list(combo), list(ce3))
            h = stable_hash(lab)
            if h in seen:
                continue
            seen.add(h)

            name = f"cfg_{cid:05d}"
            pair = "-".join(sorted(labels))
            tags = "|".join(info[v][1] for v in combo)
            faces_s = "|".join(face(v) for v in combo)

            if not args.dry_run:
                cfg_dir = os.path.join(args.out, name)
                la_written, counts, (ci, co) = write_config(atoms, combo, ce3, cfg_dir)
                pos = atoms.positions
                zr_idx = [a.index for a in atoms if a.symbol == "Zr"]
                lines = ["# === CONFIG INFO (control) ==="] + provenance + [""]
                lines.append(f"config_id        : {name}")
                lines.append(f"source_poscar    : {os.path.abspath(args.poscar)}")
                lines.append(f"n_vacancies      : {args.nvac}")
                lines.append(f"mode             : {args.mode}  |  pair_type: {pair}")
                lines.append(f"dedup_label_hash : {h}")
                lines.append(f"composicion POSCAR: Ce={counts['Ce']} La={counts['La']} O={counts['O']}")
                if ci or co:
                    lines.append(f"constraints      : in={ci} out={co} atomos fijados")
                lines.append("")
                lines.append("# VACANTES (indices del POSCAR ORIGINAL centrado, base 0)")
                for v in combo:
                    li, tag = info[v]
                    x, y, zz = pos[v]
                    nnv = sorted(shell_map[v][0])

                    zr_txt = ""
                    for izr, z in enumerate(zr_idx, start=1):
                        dzr = atoms.get_distance(v, z, mic=True)
                        zr_txt += f" d(Zr{izr}[idx={z}])={dzr:.3f}A"

                    lines.append(
                        f"  vac O idx={v:4d}  layer={li}  tag={tag}  face={face(v)}  "
                        f"coord_NN={len(nnv)}  xyz=({x:8.4f},{y:8.4f},{zz:8.4f})"
                        f"{zr_txt}"
                    )
               
                lines.append("")
                lines.append("# Ce3+ (= La en el POSCAR generado)")
                for c, labl in zip(ce3, labels):
                    x, y, zz = pos[c]

                    dstr = ", ".join(
                        f"d(vac{v})={float(atoms.get_distance(c, v, mic=True)):.3f}A"
                        for v in combo
                    )

                    zr_txt = ""
                    for izr, z in enumerate(zr_idx, start=1):
                        dzr = atoms.get_distance(c, z, mic=True)
                        zr_txt += f" d(Zr{izr}[idx={z}])={dzr:.3f}A"

                    lines.append(
                        f"  Ce3+ orig_idx={c:4d}  shell={labl:4s}  "
                        f"xyz=({x:8.4f},{y:8.4f},{zz:8.4f})  "
                        f"{dstr}{zr_txt}"
                    )

                lines.append("")
                lines.append("# POOLS por vacante (indices originales)")
                for v in combo:
                    nn_v, nnn_v = shell_map[v]
                    lines.append(f"  vac {v}: NN={sorted(nn_v)}  NNN={sorted(nnn_v)}")
                lines.append("")
                lines.append("# INDICES La EN EL POSCAR ESCRITO (verificados por coordenadas)")
                lines.append(f"  base 0: {la_written}")
                lines.append(f"  base 1 (VASP): {[i + 1 for i in la_written]}")
                lines.append("")
                lines.append("# CONTROL POST-DFT")
                lines.append("# 1. Resubstituir La->Ce manteniendo posiciones (la_to_ce / prep_vasp).")
                lines.append("# 2. Tras VASP: magnetizacion ~1 muB en los sitios objetivo, ~0 en el resto.")
                lines.append("# 3. Si algun polaron migro, reclasificar NN/NNN con las distancias de arriba.")
                with open(os.path.join(cfg_dir, "config_info.txt"), "w") as fh:
                    fh.write("\n".join(lines))

                # --- vacancy_tracking.csv: fichero estructurado y facil de
                # parsear con la posicion EXACTA en el POSCAR original de cada O
                # eliminado y de cada Ce3+. Sirve para, tras la relajacion DFT,
                # comprobar si una vacante "migro" (si el hueco en el CONTCAR ya
                # no coincide con estas coordenadas) o si un polaron se desplazo.
                trk = ["role,orig_idx,layer,tag,face,frac_x,frac_y,frac_z,"
                       "cart_x,cart_y,cart_z,coord_NN_pristine"]
                frac = atoms.get_scaled_positions(wrap=True)
                for v in combo:
                    li, tag = info[v]
                    fx, fy, fz = frac[v]
                    cx, cy, cz = pos[v]
                    trk.append(f"vacancy,{v},{li},{tag},{face(v)},"
                               f"{fx:.6f},{fy:.6f},{fz:.6f},"
                               f"{cx:.6f},{cy:.6f},{cz:.6f},{len(shell_map[v][0])}")
                for c, labl in zip(ce3, labels):
                    li, tag = info[c] if c in info else (-1, "Ce_site")
                    fx, fy, fz = frac[c]
                    cx, cy, cz = pos[c]
                    trk.append(f"ce3_{labl},{c},{li},{tag},{face(c)},"
                               f"{fx:.6f},{fy:.6f},{fz:.6f},"
                               f"{cx:.6f},{cy:.6f},{cz:.6f},")
                with open(os.path.join(cfg_dir, "vacancy_tracking.csv"), "w") as fh:
                    fh.write("\n".join(trk))

            vac_xyz = ";".join(f"{atoms.positions[v][0]:.3f}/{atoms.positions[v][1]:.3f}/{atoms.positions[v][2]:.3f}"
                               for v in combo)
            rows.append(f"{name},{'|'.join(map(str, combo))},{tags},{faces_s},{vac_xyz},"
                        f"{'|'.join(map(str, ce3))},{'|'.join(labels)},{pair},{h},no")
            cid += 1

    with open(os.path.join(args.out, "summary.csv"), "w") as f:
        f.write("\n".join(rows))
    print(f"\n\nConfiguraciones unicas: {cid}"
          + ("  [dry-run: sin carpetas]" if args.dry_run else "")
          + f"\n-> {args.out}/summary.csv")
    if args.max_ce3_combos < 999999:
        print(f"  (Ce3+ MUESTREADOS: ~{args.max_ce3_combos} distribuciones/juego de vacantes, "
              f"estratificado por pair_type, semilla {args.seed}. "
              "El minimo por juego es del subconjunto muestreado, no global.)")
    # desglose por capa de vacante
    from collections import Counter
    tags_count = Counter(r.split(",")[2] for r in rows if r.startswith("cfg_"))
    print("Desglose por capas de vacante:")
    for t, n in sorted(tags_count.items()):
        print(f"  {t:30s} {n}")


if __name__ == "__main__":
    main()
