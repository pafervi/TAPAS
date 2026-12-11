"""General enumeration mode.

Enumerate every symmetry-inequivalent vacancy set compatible with the
user-selected anion layers and physical filters, and for each unique
vacancy set stratify-sample reduced-cation (polaron) distributions
across the NN+NNN pool. Vacancy sets are deduplicated exactly under
the pristine slab space group; reduced-cation distributions are
deduplicated with the same canonical label applied to the full
(vacancy, reduced) config.

With --nanoparticle the structure is an isolated particle in a box instead of a
slab: it is centred and treated without periodic boundaries, the anion sites are
tagged by their depth below the surface (surf / subsurf / inner_N, from the
host-anion coordination) instead of by z layers, and the top/bottom face
constraints do not apply.

Memory footprint: the candidate combinations are streamed (filtered and
deduplicated on the fly), so only the symmetry-unique vacancy sets are kept
in RAM, and summary.csv is written row by row.
"""

import hashlib
import itertools
import math
import os
import random
import time

import numpy as np
from ase.io import read
from ase.geometry import get_distances

from .common import die, warn, stable_hash, get_dopants, VALID_LAYER_KEYS
from .geometry import (
    validate_and_center,
    suggest_radii,
    classify_anion_layers,
    classify_anion_depth,
    layer_tag_allowed,
    coordination_check,
    shells_for_vacancy,
    host_indices,
)
from .sampling import strata_for
from .symmetry import symmetry_permutations, canonical_label, fingerprint_fallback
from .vacsets import cluster_vacancy_sets
from .io import write_config, write_config_vacancy_only, write_config_info, provenance_header


def run_general(args):
    """Enumerate symmetry-inequivalent vacancy sets and stratify-sample
    reduced-cation distributions per set."""
    if getattr(args, "symprec", None) is None:
        args.symprec = 1e-3
    if getattr(args, "red_per_vac", None) is None:
        args.red_per_vac = 2

    keys = [k.strip() for k in args.vac_layers.split(",") if k.strip()]
    bad_keys = [k for k in keys if k not in VALID_LAYER_KEYS]
    if bad_keys:
        die(f"Unrecognized --vac-layers keys: {bad_keys}. Valid: {sorted(VALID_LAYER_KEYS)}")

    nano = bool(getattr(args, "nanoparticle", False))
    mode = args.mode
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
                                        dopants=dopants)

    n_host = sum(1 for a in atoms if a.symbol == args.host_cation)
    n_anion = sum(1 for a in atoms if a.symbol == args.anion)
    n_dop = "".join(f"{d}{sum(1 for a in atoms if a.symbol == d)}" for d in dopants)
    if nano:
        print(f" Nanoparticle: {args.host_cation}{n_host}{n_dop}{args.anion}{n_anion}  |  "
              f"smallest vacuum gap: {vacuum:.2f} A (non-periodic)")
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

    if nano:
        info, layers = classify_anion_depth(atoms, args.host_cation, args.anion, r_nn, dopants)
        print("  Anion depth classes: "
              + ", ".join(f"{(info[l[0]][1])}={len(l)}" for l in layers))
    else:
        info, layers = classify_anion_layers(atoms, args.anion, args.layer_tol)

    allowed = sorted(idx for idx, (li, tag) in info.items() if layer_tag_allowed(tag, keys))
    if not allowed:
        die("No eligible anion site with those --vac-layers")

    if args.host_coord is not None:
        coordination_check(atoms, allowed, r_nn, args.host_cation,
                           allowed_coord=set(args.host_coord), force=args.force,
                           dopants=dopants)
    else:
        print("  Coordination check skipped (--host-coord not set).")

    z = atoms.positions[:, 2]
    zmid = (z.max() + z.min()) / 2.0
    band = args.face_band

    def face(idx):
        if nano:
            return "np"
        dz = atoms.positions[idx, 2] - zmid
        return "top" if dz > band else ("bottom" if dz < -band else "mid")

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

    # 1. Precomputed per-site tables (faces, NN/NNN shells, pair distances)
    face_of = {v: face(v) for v in allowed}
    shell_cache = {v: shells_for_vacancy(atoms, v, r_nn, r_nnn, args.host_cation)
                   for v in allowed}
    row_of = {v: k for k, v in enumerate(allowed)}
    cluster_vac = getattr(args, "cluster_vac", None)
    need_dist = args.min_vac_dist > 0 and args.nvac > 1
    if need_dist or cluster_vac:
        pos_a = atoms.positions[allowed]
        _, Dm = get_distances(pos_a, pos_a, cell=atoms.cell, pbc=atoms.pbc)
    min_lost = getattr(args, "min_bonds_lost", None)
    need_bonds = (args.max_bonds_lost is not None or min_lost is not None) and args.nvac > 1
    P = np.asarray(perms, dtype=np.int64) if perms else None

    # 2. Stream the candidate vacancy sets: physical filters, then exact
    #    symmetry dedup of the survivors (first occurrence is kept).
    vac_combos, seen_vac = [], set()
    n_filtered = 0
    n_scanned = 0
    total_scan = math.comb(len(allowed), args.nvac)
    report_scan = max(10000, total_scan // 100)
    t_scan = time.time()
    for combo in ([] if cluster_vac else itertools.combinations(allowed, args.nvac)):
        n_scanned += 1
        if n_scanned % report_scan == 0:
            el = time.time() - t_scan
            print(f"\r  scanning combinations {n_scanned}/{total_scan} "
                  f"({100 * n_scanned / total_scan:.1f}%)  passed={n_filtered}  "
                  f"unique={len(vac_combos)}  {int(el)}s   ", end="", flush=True)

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
        if P is not None:
            best = min(map(tuple, np.sort(P[:, list(combo)], axis=1).tolist()))
            if best in seen_vac:
                continue
            seen_vac.add(best)
        vac_combos.append(combo)
    if n_scanned >= report_scan:
        print("\r" + " " * 100 + "\r", end="")

    vac_clusters = None
    if cluster_vac:
        # no enumeration: draw admissible sets at random, cluster them, keep one per cluster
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
            args.max_bonds_lost if need_bonds else None, args.vac_samples, perms, args.seed,
            min_bonds_lost=min_lost if need_bonds else None)
        vac_combos = [tuple(int(x) for x in r) for r in vac_clusters["reps"]]
        n_filtered = len(vac_combos)
    else:
        print(f" Eligible anion sites: {len(allowed)}  |  "
              f"vacancy combinations (filtered): {n_filtered}")
        if perms:
            print(f"  Vacancy sets after symmetry dedup: {len(vac_combos)} "
                  f"(from {n_filtered})")

    # 3. Provenance and output setup
    provenance = provenance_header(
        args, dedup_method, n_symops,
        after=[f"# r_nn={r_nn} r_nnn={r_nnn} layer_tol={'auto' if args.layer_tol is None else args.layer_tol}",
               (f"# particle_centered=yes min_vacuum_gap={vacuum:.2f}A" if nano
                else f"# slab_centered=yes vacuum={vacuum:.2f}A")]
              + ([f"# cluster_vac={cluster_vac} vac_samples={args.vac_samples} seed={args.seed} "
                  f"est_symmetry_unique_sets={vac_clusters['total']:.4g}"] if cluster_vac else []))

    out_dir = args.out or "configs_out"
    if args.no_proxy:
        header = "config_id,vac_sites,vac_tags,vac_faces,vac_xyz"
    else:
        header = ("config_id,vac_sites,vac_tags,vac_faces,vac_xyz,proxy_sites,"
                  "proxy_shell_labels,pair_type,dedup_label,truncated")

    summary_fh = None
    if not args.dry_run:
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

    def emit(line):
        if summary_fh is not None:
            summary_fh.write(line + "\n")

    seen, cid = set(), 0
    breakdown_layers = {}
    n_red = args.red_per_vac * args.nvac
    n_skip_pool = n_skip_strata = 0

    t_start = time.time()
    total_vc = len(vac_combos)
    report_every = max(1, total_vc // 200)

    try:
        for idx_vc, combo in enumerate(vac_combos):
            if idx_vc % report_every == 0 or idx_vc == total_vc - 1:
                elapsed = time.time() - t_start
                rate = (idx_vc + 1) / elapsed if elapsed > 0 else 0
                eta = int((total_vc - (idx_vc + 1)) / rate) if rate > 0 else 0
                pct = ((idx_vc + 1) / total_vc) * 100
                print(f"\r  combos {idx_vc + 1}/{total_vc} ({pct:.1f}%)  "
                      f"unique={cid}  {int(rate)} combo/s  ETA {eta}s   ",
                      end="", flush=True)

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

            # Normal path: build NN/NNN pools per vacancy and sample reduced cations
            shell_map, union_nn, union_nnn = {}, set(), set()
            for v in combo:
                nn, nnn = shell_cache[v]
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
                n_skip_pool += 1
                continue

            # Deterministic per-combo RNG for reproducible stratified sampling
            _combo_seed = int(hashlib.sha1(repr(tuple(sorted(combo))).encode())
                              .hexdigest()[:8], 16)
            _rng = random.Random(args.seed + _combo_seed)
            nn_pool = sorted(union_nn)
            nnn_pool = sorted(union_nnn)

            strata = [(n_nn, n_red - n_nn)
                      for n_nn in strata_for(len(nn_pool), len(nnn_pool), n_red, args.nvac, args.red_shell)]
            if not strata:
                n_skip_strata += 1
                continue

            per_stratum = max(1, args.max_red_combos // len(strata))

            def sample_stratum(n_nn, n_nnn, k):
                total = math.comb(len(nn_pool), n_nn) * math.comb(len(nnn_pool), n_nnn)
                out = set()
                if total <= k:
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

            candidate_red = []
            for n_nn, n_nnn in strata:
                candidate_red.extend(sample_stratum(n_nn, n_nnn, per_stratum))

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
                    cfg_dir = os.path.join(out_dir, name)
                    proxy_written, counts, cons = write_config(
                        atoms, combo, red, cfg_dir,
                        args.host_cation, args.proxy_cation, args.anion, dopants
                    )
                    write_config_info(
                        os.path.join(cfg_dir, "config_info.txt"),
                        atoms, provenance, name,
                        os.path.abspath(args.poscar), args.nvac,
                        mode_tag="nanoparticle" if nano else mode, pair_type=pair, dedup_hash=h,
                        counts=counts, host=args.host_cation,
                        proxy=args.proxy_cation, anion=args.anion,
                        vac_combo=combo, info_layers=info, face_fn=face,
                        red_sites=red, red_labels=labels,
                        shell_pools=shell_map, proxy_written=proxy_written,
                        constraints=cons, dopants=dopants,
                    )

                emit(
                    f"{name},{'|'.join(map(str, combo))},{tags},{faces_s},{vac_xyz},"
                    f"{'|'.join(map(str, red))},{'|'.join(labels)},{pair},{h},no"
                )
                cid += 1
    finally:
        if summary_fh is not None:
            summary_fh.close()

    print(f"\n\nUnique configurations: {cid}"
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
