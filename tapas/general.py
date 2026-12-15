"""General enumeration mode.

Enumerate every symmetry-inequivalent vacancy set compatible with the
user-selected anion layers and physical filters, and for each unique
vacancy set stratify-sample reduced-cation (polaron) distributions
across the NN+NNN pool. Vacancy sets are deduplicated exactly under
the pristine slab space group; reduced-cation distributions are
deduplicated with the same canonical label applied to the full
(vacancy, reduced) config.

With --bulk the structure is a fully periodic crystal (no vacuum): there are no faces
or layers, every anion site is tagged "bulk" and distances use the minimum image in the
three directions. With --fixed-vac some anion sites are empty in every configuration
(a sub-stoichiometric phase with its anion sublattice completed in the POSCAR) and the
--nvac vacancies are enumerated on top of them.

With --nanoparticle the structure is an isolated particle in a box instead of a
slab: it is centred and treated without periodic boundaries, the anion sites are
tagged by their depth below the surface (surf / subsurf / inner_N, from the
host-anion coordination) instead of by z layers, and the top/bottom face
constraints do not apply.

Memory footprint: the candidate combinations are streamed (filtered and
deduplicated on the fly), so only the symmetry-unique vacancy sets are kept
in RAM, and summary.csv is written row by row.

Layout of the module (one step of the run per function):

    run_general            orchestration: the five steps below, then the report
    _load_system           read, validate and analyse the structure -> `System`
    _select_vacancy_sets   filtered, symmetry-unique vacancy sets (enumerated)
    _cluster_vacancy_sets  representative vacancy sets (--cluster-vac)
    _sample_reduced_cations  stratified draw of reduced-cation placements for one set
    _write_candidate       POSCAR + config_info.txt of one configuration
    _provenance, _open_outputs, _print_report   header, summary files and final report
"""

import hashlib
import itertools
import math
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
from ase.io import read
from ase.geometry import get_distances

from .common import die, warn, stable_hash, get_dopants, Progress, VALID_LAYER_KEYS
from .geometry import (
    validate_and_center,
    suggest_radii,
    classify_anion_layers,
    classify_anion_depth,
    classify_anion_bulk,
    cell_heights,
    layer_tag_allowed,
    coordination_check,
    shells_for_vacancy,
    host_indices,
)
from .sampling import strata_for
from .symmetry import symmetry_permutations, canonical_label, fingerprint_fallback
from .vacsets import cluster_vacancy_sets
from .io import write_config, write_config_vacancy_only, write_config_info, provenance_header


@dataclass
class System:
    """The analysed structure and everything derived from it that the later steps share."""
    atoms: object
    vacuum: float
    nano: bool
    bulk: bool
    fixed: tuple               # anion sites empty in every configuration (--fixed-vac)
    mode: str                  # face constraint actually used ("all" for a nanoparticle)
    dopants: tuple
    r_nn: float
    r_nnn: float
    info: dict                 # anion index -> (layer, tag)
    allowed: list              # eligible anion sites (sorted atom indices)
    perms: object              # symmetry permutations (list) or None
    P: object                  # the same as an int64 array, or None
    dedup_method: str
    n_symops: int
    zmid: float
    band: float
    face_of: dict = field(default_factory=dict)       # eligible site -> top / bottom / mid / np
    shell_cache: dict = field(default_factory=dict)   # eligible site -> (NN, NNN) host indices

    def face(self, idx):
        """Face of an anion site: top / bottom / mid of the slab, or "np" for a particle."""
        if self.nano:
            return "np"
        if self.bulk:
            return "bulk"
        dz = self.atoms.positions[idx, 2] - self.zmid
        return "top" if dz > self.band else ("bottom" if dz < -self.band else "mid")


# ---------------------------------------------------------------------------
# 1. Structure
# ---------------------------------------------------------------------------

def _load_system(args):
    """Read the POSCAR, validate and centre it, calibrate the radii, tag and select the
    anion sites, check the coordination and find the symmetry operations."""
    keys = [k.strip() for k in args.vac_layers.split(",") if k.strip()]
    bad_keys = [k for k in keys if k not in VALID_LAYER_KEYS]
    if bad_keys:
        die(f"Unrecognized --vac-layers keys: {bad_keys}. Valid: {sorted(VALID_LAYER_KEYS)}")

    nano = bool(getattr(args, "nanoparticle", False))
    bulk = bool(getattr(args, "bulk", False))
    mode = args.mode
    if bulk:
        if mode != "all":
            warn(f"--mode {mode} refers to the top/bottom faces of a slab and is ignored "
                 "with --bulk (all sites are eligible)")
            mode = "all"
        if args.layer_tol is not None:
            warn("--layer-tol is ignored with --bulk (there are no layers)")
    if nano:
        if mode != "all":
            warn(f"--mode {mode} refers to the top/bottom faces of a slab and is ignored "
                 "with --nanoparticle (all sites are eligible)")
            mode = "all"
        if args.layer_tol is not None:
            warn("--layer-tol is ignored with --nanoparticle (anion depth comes from the "
                 "host-anion coordination)")

    atoms = read(args.poscar)
    dopants = get_dopants(args)
    atoms, vacuum = validate_and_center(atoms, args.host_cation, args.proxy_cation,
                                        args.anion, strict=True, nanoparticle=nano,
                                        dopants=dopants, bulk=bulk)

    n_host = sum(1 for a in atoms if a.symbol == args.host_cation)
    n_anion = sum(1 for a in atoms if a.symbol == args.anion)
    n_dop = "".join(f"{d}{sum(1 for a in atoms if a.symbol == d)}" for d in dopants)
    if nano:
        print(f" Nanoparticle: {args.host_cation}{n_host}{n_dop}{args.anion}{n_anion}  |  "
              f"smallest vacuum gap: {vacuum:.2f} A (non-periodic)")
    elif bulk:
        print(f" Bulk: {args.host_cation}{n_host}{n_dop}{args.anion}{n_anion}  |  periodic in "
              "the three directions")
    else:
        print(f" Slab: {args.host_cation}{n_host}{n_dop}{args.anion}{n_anion}  |  "
              f"detected vacuum: {vacuum:.2f} A")
    if dopants:
        print(f"  Dopants: {', '.join(dopants)} (not reducible: never polaron sites; "
              "counted as cations in the radii calibration, coordination check and anion depth)")

    r1, r2 = suggest_radii(atoms, args.host_cation, args.anion, dopants)
    r_nn = args.r_nn if args.r_nn is not None else r1
    r_nnn = args.r_nnn if args.r_nnn is not None else r2
    if r_nn >= r_nnn:
        die(f"r_nn ({r_nn}) must be smaller than r_nnn ({r_nnn})")
    radii_src = ("auto" if args.r_nn is None and args.r_nnn is None
                 else f"user-set; suggested from the slab: {r1}/{r2}")
    print(f" Radii: r_nn={r_nn} A, r_nnn={r_nnn} A ({radii_src})")

    if bulk:
        small = [f"{'abc'[i]} = {h:.2f}" for i, h in enumerate(cell_heights(atoms)) if h < 2 * r_nnn]
        if small:
            warn(f"cell heights below 2 x r_nnn ({2 * r_nnn:.2f} A): {', '.join(small)} A. A shell "
                 "can reach the same atom through two periodic images and the pools count it "
                 "once; use a supercell")
        info, layers = classify_anion_bulk(atoms, args.anion)
        print(f"  Anion sites: {len(layers[0])} (bulk, all eligible)")
    elif nano:
        info, layers = classify_anion_depth(atoms, args.host_cation, args.anion, r_nn, dopants)
        print("  Anion depth classes: "
              + ", ".join(f"{(info[l[0]][1])}={len(l)}" for l in layers))
    else:
        info, layers = classify_anion_layers(atoms, args.anion, args.layer_tol)

    fixed = tuple(sorted(int(i) for i in (getattr(args, "fixed_vac", None) or ())))
    for i in fixed:
        if i not in info:
            die(f"--fixed-vac {i} is not an {args.anion} atom of the input structure")
    allowed = sorted(idx for idx, (li, tag) in info.items()
                     if layer_tag_allowed(tag, keys) and idx not in fixed)
    if fixed:
        print(f"  Fixed vacancies: {len(fixed)} {args.anion} sites {list(fixed)} (empty in every "
              f"configuration); --nvac {args.nvac} more enumerated among {len(allowed)} sites")
    if not allowed and args.nvac > 0:
        die("No eligible anion site with those --vac-layers")

    if args.host_coord is not None:
        coordination_check(atoms, sorted(allowed + list(fixed)), r_nn, args.host_cation,
                           allowed_coord=set(args.host_coord), force=args.force,
                           dopants=dopants)
    else:
        print("  Coordination check skipped (--host-coord not set).")

    z = atoms.positions[:, 2]
    perms = symmetry_permutations(atoms, args.symprec)
    dedup_method = ("exact_point_group" if nano else "exact_spglib_symmetry") if perms \
        else "distance_depth_fingerprint"
    n_symops = len(perms) if perms else 0
    print(f"  Deduplication method: {dedup_method}")
    if perms:
        print(f"  Symmetry operations: {n_symops} (symprec {args.symprec})")
        if nano and n_symops <= 1:
            print("  The particle has no symmetry at this tolerance: every vacancy set counts as "
                  "distinct. If it is a slightly distorted symmetric particle, raise --symprec "
                  "(0.01-0.1) to recover its point group.")
        elif nano:
            print("  (point group of the particle, found in its own frame, independent of the box axes)")

    system = System(
        atoms=atoms, vacuum=vacuum, nano=nano, bulk=bulk, fixed=fixed, mode=mode, dopants=dopants,
        r_nn=r_nn, r_nnn=r_nnn, info=info, allowed=allowed, perms=perms,
        P=np.asarray(perms, dtype=np.int64) if perms else None,
        dedup_method=dedup_method, n_symops=n_symops,
        zmid=(z.max() + z.min()) / 2.0, band=args.face_band)
    # per-site tables: faces and NN/NNN shells of every eligible site
    sites = sorted(allowed + list(fixed))
    system.face_of = {v: system.face(v) for v in sites}
    system.shell_cache = {v: shells_for_vacancy(atoms, v, r_nn, r_nnn, args.host_cation)
                          for v in sites}
    return system


# ---------------------------------------------------------------------------
# 2. Vacancy sets
# ---------------------------------------------------------------------------

def _bonds_lost_filter(args, n_total=None):
    """(needed, min_bonds_lost): the --min/--max-bonds-lost filters act on sets of >= 2 vacancies."""
    min_lost = getattr(args, "min_bonds_lost", None)
    n_total = args.nvac if n_total is None else n_total
    need = (args.max_bonds_lost is not None or min_lost is not None) and n_total > 1
    return need, min_lost


def _select_vacancy_sets(args, system):
    """Stream the candidate vacancy sets: physical filters, then exact symmetry dedup of
    the survivors (the first occurrence is kept). Returns the list of vacancy sets."""
    atoms, allowed, shell_cache, face_of = system.atoms, system.allowed, system.shell_cache, system.face_of
    perms_arr, mode = system.P, system.mode
    fixed = system.fixed
    n_total = args.nvac + len(fixed)
    sites = sorted(list(allowed) + list(fixed))
    row_of = {v: k for k, v in enumerate(sites)}
    need_dist = args.min_vac_dist > 0 and n_total > 1
    if need_dist:
        pos_a = atoms.positions[sites]
        _, Dm = get_distances(pos_a, pos_a, cell=atoms.cell, pbc=atoms.pbc)
    need_bonds, min_lost = _bonds_lost_filter(args, n_total)

    vac_combos, seen_vac = [], set()
    n_filtered = 0
    n_scanned = 0
    total_scan = math.comb(len(allowed), args.nvac)
    report_scan = max(10000, total_scan // 100)
    t_scan = time.time()
    scan_progress = Progress()
    for extra in itertools.combinations(allowed, args.nvac):
        combo = tuple(sorted(fixed + extra))      # the whole vacancy set, fixed sites included
        n_scanned += 1
        if n_scanned % report_scan == 0:
            el = time.time() - t_scan
            scan_progress(f"  scanning combinations {n_scanned}/{total_scan} "
                          f"({100 * n_scanned / total_scan:.1f}%)  passed={n_filtered}  "
                          f"unique={len(vac_combos)}  {int(el)}s   ")

        faces = {face_of[i] for i in combo}
        if mode == "same_face" and len(faces - {"mid"}) > 1:
            continue
        if mode == "both_faces" and not {"top", "bottom"} <= faces:
            continue
        if need_dist:
            ri = [row_of[v] for v in combo]
            too_close = False
            for a in range(len(ri) - 1):
                Da = Dm[ri[a]]
                for b in range(a + 1, len(ri)):
                    if Da[ri[b]] < args.min_vac_dist:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                continue
        if need_bonds:
            lost_count = {}
            bad = False
            for v in combo:
                for ce in shell_cache[v][0]:
                    n_lost = lost_count.get(ce, 0) + 1
                    lost_count[ce] = n_lost
                    if args.max_bonds_lost is not None and n_lost > args.max_bonds_lost:
                        bad = True
                        break
                if bad:
                    break
            if bad:
                continue
            if min_lost is not None and max(lost_count.values(), default=0) < min_lost:
                continue

        n_filtered += 1
        if perms_arr is not None:
            best = min(map(tuple, np.sort(perms_arr[:, list(combo)], axis=1).tolist()))
            if best in seen_vac:
                continue
            seen_vac.add(best)
        vac_combos.append(combo)
    scan_progress.clear()

    print(f" Eligible anion sites: {len(allowed)}  |  "
          f"vacancy combinations (filtered): {n_filtered}")
    if system.perms:
        print(f"  Vacancy sets after symmetry dedup: {len(vac_combos)} "
              f"(from {n_filtered})")
    return vac_combos


def _cluster_vacancy_sets(args, system):
    """--cluster-vac: no enumeration; draw admissible vacancy sets at random, cluster them
    and keep one representative per cluster. Returns (vac_combos, vac_clusters)."""
    atoms, allowed, shell_cache, info = system.atoms, system.allowed, system.shell_cache, system.info
    cluster_vac = args.cluster_vac
    if system.fixed:
        die("--cluster-vac cannot be combined with --fixed-vac")
    pos_a = atoms.positions[allowed]
    _, Dm = get_distances(pos_a, pos_a, cell=atoms.cell, pbc=atoms.pbc)
    need_dist = args.min_vac_dist > 0 and args.nvac > 1
    need_bonds, min_lost = _bonds_lost_filter(args)

    ce_all = host_indices(atoms, args.host_cation)
    col = {int(c): j for j, c in enumerate(ce_all)}
    nn_mat = np.zeros((len(allowed), len(ce_all)), bool)
    shell_mat = np.zeros_like(nn_mat)
    for i, v in enumerate(allowed):
        for c in shell_cache[v][0]:
            nn_mat[i, col[c]] = True
            shell_mat[i, col[c]] = True
        for c in shell_cache[v][1]:
            shell_mat[i, col[c]] = True
    tag_names = sorted({info[v][1] for v in allowed})
    tag_id = np.array([tag_names.index(info[v][1]) for v in allowed])
    o_all = host_indices(atoms, args.anion)
    _, Doo = get_distances(atoms.positions[o_all], atoms.positions[o_all],
                           cell=atoms.cell, pbc=atoms.pbc)
    doo = float(Doo[Doo > 1e-6].min())
    print(f" Eligible anion sites: {len(allowed)}  |  selecting {cluster_vac} representative "
          f"vacancy sets of {args.nvac} from {args.vac_samples} random draws")
    vac_clusters = cluster_vacancy_sets(
        allowed, Dm, nn_mat, shell_mat, tag_id, len(tag_names), atoms.positions[allowed], doo,
        args.nvac, cluster_vac, args.min_vac_dist if need_dist else 0.0,
        args.max_bonds_lost if need_bonds else None, args.vac_samples, system.perms, args.seed,
        min_bonds_lost=min_lost if need_bonds else None)
    vac_combos = [tuple(int(x) for x in r) for r in vac_clusters["reps"]]
    return vac_combos, vac_clusters


# ---------------------------------------------------------------------------
# 3. Reduced-cation placements of one vacancy set
# ---------------------------------------------------------------------------

def _sample_stratum(rng, nn_pool, nnn_pool, n_nn, n_nnn, k):
    """Up to `k` distinct reduced-cation placements with `n_nn` sites from the first-shell
    pool and `n_nnn` from the second-shell-only pool: all of them if the stratum is that
    small, otherwise random draws (bounded attempts)."""
    total = math.comb(len(nn_pool), n_nn) * math.comb(len(nnn_pool), n_nnn)
    out = set()
    if total <= k:
        for a in itertools.combinations(nn_pool, n_nn):
            for b in itertools.combinations(nnn_pool, n_nnn):
                out.add(tuple(sorted(a + b)))
        return out
    tries = 0
    while len(out) < k and tries < k * 20:
        a = tuple(rng.sample(nn_pool, n_nn)) if n_nn else ()
        b = tuple(rng.sample(nnn_pool, n_nnn)) if n_nnn else ()
        out.add(tuple(sorted(a + b)))
        tries += 1
    return out


def _sample_reduced_cations(args, system, combo, n_red):
    """NN/NNN pools of a vacancy set and its stratified sample of reduced-cation placements.

    Returns (status, candidates, union_nn, shell_map). `status` is "ok", "pool" (the pool is
    smaller than the number of reduced cations) or "strata" (no viable NN/NNN stratum).
    """
    shell_map, union_nn, union_nnn = {}, set(), set()
    for v in combo:
        nn, nnn = system.shell_cache[v]
        shell_map[v] = (set(nn), set(nnn))
        union_nn |= set(nn)
        union_nnn |= set(nnn)
    union_nnn -= union_nn

    if args.red_shell == "nn":
        pool = sorted(union_nn)
    elif args.red_shell == "nnn":
        pool = sorted(union_nnn)
    else:
        pool = sorted(union_nn | union_nnn)
    if len(pool) < n_red:
        return "pool", [], union_nn, shell_map

    # Deterministic per-combo RNG for reproducible stratified sampling
    combo_seed = int(hashlib.sha1(repr(tuple(sorted(combo))).encode()).hexdigest()[:8], 16)
    rng = random.Random(args.seed + combo_seed)
    nn_pool = sorted(union_nn)
    nnn_pool = sorted(union_nnn)

    strata = [(n_nn, n_red - n_nn)
              for n_nn in strata_for(len(nn_pool), len(nnn_pool), n_red, len(combo), args.red_shell)]
    if not strata:
        return "strata", [], union_nn, shell_map
    per_stratum = max(1, args.max_red_combos // len(strata))

    candidates = []
    for n_nn, n_nnn in strata:
        candidates.extend(_sample_stratum(rng, nn_pool, nnn_pool, n_nn, n_nnn, per_stratum))
    return "ok", candidates, union_nn, shell_map


# ---------------------------------------------------------------------------
# 4. Output of one configuration
# ---------------------------------------------------------------------------

def _write_candidate(args, system, provenance, out_dir, name, combo, red, labels, pair, h,
                     shell_map):
    """Write cfg_NNNNN/POSCAR and cfg_NNNNN/config_info.txt."""
    cfg_dir = os.path.join(out_dir, name)
    proxy_written, counts, cons = write_config(
        system.atoms, combo, red, cfg_dir,
        args.host_cation, args.proxy_cation, args.anion, system.dopants
    )
    write_config_info(
        os.path.join(cfg_dir, "config_info.txt"),
        system.atoms, provenance, name,
        os.path.abspath(args.poscar), len(combo),
        mode_tag="nanoparticle" if system.nano else "bulk" if system.bulk else system.mode, pair_type=pair, dedup_hash=h,
        counts=counts, host=args.host_cation,
        proxy=args.proxy_cation, anion=args.anion,
        vac_combo=combo, info_layers=system.info, face_fn=system.face,
        red_sites=red, red_labels=labels,
        shell_pools=shell_map, proxy_written=proxy_written,
        constraints=cons, dopants=system.dopants,
    )


def _provenance(args, system, cluster_vac, vac_clusters):
    """Header lines of summary.csv and of every config_info.txt."""
    return provenance_header(
        args, system.dedup_method, system.n_symops,
        after=[f"# r_nn={system.r_nn} r_nnn={system.r_nnn} "
               f"layer_tol={'auto' if args.layer_tol is None else args.layer_tol}",
               (f"# particle_centered=yes min_vacuum_gap={system.vacuum:.2f}A" if system.nano
                else "# bulk=yes periodic=xyz" if system.bulk
                else f"# slab_centered=yes vacuum={system.vacuum:.2f}A")]
              + ([f"# cluster_vac={cluster_vac} vac_samples={args.vac_samples} seed={args.seed} "
                  f"est_symmetry_unique_sets={vac_clusters['total']:.4g}"] if cluster_vac else []))


def _open_outputs(args, info, out_dir, provenance, vac_combos, vac_clusters):
    """Create the output folder and open summary.csv (written row by row); with
    --cluster-vac also write vac_clusters.csv. Returns the summary file, or None for --dry-run."""
    if args.dry_run:
        return None
    if args.no_proxy:
        header = "config_id,vac_sites,vac_tags,vac_faces,vac_xyz"
    else:
        header = ("config_id,vac_sites,vac_tags,vac_faces,vac_xyz,proxy_sites,"
                  "proxy_shell_labels,pair_type,dedup_label,truncated")
    os.makedirs(out_dir, exist_ok=True)
    summary_fh = open(os.path.join(out_dir, "summary.csv"), "w")
    summary_fh.write("\n".join(provenance + [header]) + "\n")
    if vac_clusters is not None:
        with open(os.path.join(out_dir, "vac_clusters.csv"), "w") as fh:
            fh.write("\n".join(provenance + [
                "vac_sites,vac_tags,est_sets_represented,pct_of_admissible"]
                + [f"{'|'.join(map(str, c))},{'|'.join(info[v][1] for v in c)},"
                   f"{s:.4g},{100.0 * s / vac_clusters['total']:.3f}"
                   for c, s in zip(vac_combos, vac_clusters['sizes'])]) + "\n")
    return summary_fh


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run_general(args):
    """Enumerate symmetry-inequivalent vacancy sets and stratify-sample
    reduced-cation distributions per set."""
    if getattr(args, "symprec", None) is None:
        args.symprec = 1e-3
    if getattr(args, "red_per_vac", None) is None:
        args.red_per_vac = 2

    system = _load_system(args)
    atoms, info, perms, P = system.atoms, system.info, system.perms, system.P
    face_of = system.face_of

    # vacancy sets: enumerated, or (--cluster-vac) sampled and clustered
    cluster_vac = getattr(args, "cluster_vac", None)
    if cluster_vac:
        vac_combos, vac_clusters = _cluster_vacancy_sets(args, system)
    else:
        vac_combos, vac_clusters = _select_vacancy_sets(args, system), None

    provenance = _provenance(args, system, cluster_vac, vac_clusters)
    out_dir = args.out or "configs_out"
    summary_fh = _open_outputs(args, info, out_dir, provenance, vac_combos, vac_clusters)

    def emit(line):
        if summary_fh is not None:
            summary_fh.write(line + "\n")

    seen, cid = set(), 0
    breakdown_layers = {}
    n_total = args.nvac + len(system.fixed)
    n_red = args.red_per_vac * n_total
    n_skip_pool = n_skip_strata = 0

    t_start = time.time()
    progress = Progress()
    total_vc = len(vac_combos)
    report_every = max(1, total_vc // 200)

    try:
        for idx_vc, combo in enumerate(vac_combos):
            if idx_vc % report_every == 0 or idx_vc == total_vc - 1:
                elapsed = time.time() - t_start
                rate = (idx_vc + 1) / elapsed if elapsed > 0 else 0
                eta = int((total_vc - (idx_vc + 1)) / rate) if rate > 0 else 0
                pct = ((idx_vc + 1) / total_vc) * 100
                progress(f"  combos {idx_vc + 1}/{total_vc} ({pct:.1f}%)  "
                         f"unique={cid}  {int(rate)} combo/s  ETA {eta}s   ",
                         force=idx_vc == total_vc - 1)

            tags = "|".join(info[v][1] for v in combo)
            faces_s = "|".join(face_of[v] for v in combo)
            vac_xyz = ";".join(
                f"{atoms.positions[v][0]:.3f}/{atoms.positions[v][1]:.3f}/"
                f"{atoms.positions[v][2]:.3f}" for v in combo
            )

            # No-proxy mode: one entry per unique vacancy set
            if args.no_proxy:
                if perms:
                    lab = min(tuple(sorted(int(p[v]) for v in combo)) for p in perms)
                else:
                    lab = fingerprint_fallback(atoms, list(combo), [])
                h = stable_hash(lab)
                if h in seen:
                    continue
                seen.add(h)
                name = f"cfg_{cid:05d}"
                for v in combo:
                    breakdown_layers[info[v][1]] = breakdown_layers.get(info[v][1], 0) + 1
                if not args.dry_run:
                    cfg_dir = os.path.join(out_dir, name)
                    write_config_vacancy_only(atoms, combo, cfg_dir, args.anion)
                emit(f"{name},{'|'.join(map(str, combo))},{tags},{faces_s},{vac_xyz}")
                cid += 1
                continue

            # Normal path: NN/NNN pools per vacancy, stratified sample of reduced cations
            status, candidate_red, union_nn, shell_map = _sample_reduced_cations(
                args, system, combo, n_red)
            if status == "pool":
                n_skip_pool += 1
                continue
            if status == "strata":
                n_skip_strata += 1
                continue

            for red in candidate_red:
                labels = ["NN" if c in union_nn else "NNN" for c in red]
                if perms:
                    lab = canonical_label(combo, red, P)
                else:
                    lab = fingerprint_fallback(atoms, list(combo), list(red))
                h = stable_hash(lab)
                if h in seen:
                    continue
                seen.add(h)

                name = f"cfg_{cid:05d}"
                pair = "-".join(sorted(labels))
                for v in combo:
                    breakdown_layers[info[v][1]] = breakdown_layers.get(info[v][1], 0) + 1

                if not args.dry_run:
                    _write_candidate(args, system, provenance, out_dir, name, combo, red,
                                     labels, pair, h, shell_map)

                emit(
                    f"{name},{'|'.join(map(str, combo))},{tags},{faces_s},{vac_xyz},"
                    f"{'|'.join(map(str, red))},{'|'.join(labels)},{pair},{h},no"
                )
                cid += 1
    finally:
        if summary_fh is not None:
            summary_fh.close()

    progress.end()
    _print_report(args, out_dir, cid, total_vc, n_skip_pool, n_skip_strata, n_red,
                  breakdown_layers)


def _print_report(args, out_dir, cid, total_vc, n_skip_pool, n_skip_strata, n_red,
                  breakdown_layers):
    """Final summary printed at the end of the run."""
    print(f"\nUnique configurations: {cid}"
          + ("  [dry-run: no files written]" if args.dry_run else ""))
    if not args.dry_run:
        print(f"-> {out_dir}/summary.csv")
    if not args.no_proxy:
        print(f"  Vacancy sets with reduced-cation placements: "
              f"{total_vc - n_skip_pool - n_skip_strata} of {total_vc} "
              f"(skipped: {n_skip_pool} with NN/NNN pool < {n_red}, "
              f"{n_skip_strata} with no viable NN/NNN stratum)")
        if args.max_red_combos < 999999:
            print(f"  (Reduced sites SAMPLED: ~{args.max_red_combos} distributions "
                  f"per vacancy set, stratified by pair_type, seed {args.seed}. "
                  "Per-set minimum is from the sampled subset, not global.)")

    print("Breakdown by vacancy layer:")
    for l_name in sorted(breakdown_layers.keys()):
        print(f"  {l_name:<30} {breakdown_layers[l_name]}")
