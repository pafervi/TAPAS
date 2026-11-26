"""General enumeration mode.

Enumerate every symmetry-inequivalent vacancy set compatible with the
user-selected anion layers and physical filters, and for each unique
vacancy set stratify-sample reduced-cation (polaron) distributions
across the NN+NNN pool. Vacancy sets are deduplicated exactly under
the pristine slab space group; reduced-cation distributions are
deduplicated with the same canonical label applied to the full
(vacancy, reduced) config.

Memory footprint: the candidate combinations are streamed (filtered and
deduplicated on the fly), so only the symmetry-unique vacancy sets are kept
in RAM, and summary.csv is written row by row.
"""

import datetime
import hashlib
import itertools
import math
import os
import random
import sys
import time

import numpy as np
from ase.io import read
from ase.geometry import get_distances

try:
    import spglib
    HAVE_SPGLIB = True
except ImportError:
    HAVE_SPGLIB = False

from .common import die, stable_hash, VALID_LAYER_KEYS
from .geometry import (
    validate_and_center,
    suggest_radii,
    classify_anion_layers,
    coordination_check,
    shells_for_vacancy,
)
from .symmetry import symmetry_permutations, canonical_label, fingerprint_fallback
from .io import write_config, write_config_vacancy_only, write_config_info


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

    atoms = read(args.poscar)
    atoms, vacuum = validate_and_center(atoms, args.host_cation, args.proxy_cation,
                                        args.anion, strict=True)

    n_host = sum(1 for a in atoms if a.symbol == args.host_cation)
    n_anion = sum(1 for a in atoms if a.symbol == args.anion)
    print(f" Slab: {args.host_cation}{n_host}{args.anion}{n_anion}  |  "
          f"detected vacuum: {vacuum:.2f} A")

    r1, r2 = suggest_radii(atoms, args.host_cation, args.anion)
    r_nn = args.r_nn if args.r_nn is not None else r1
    r_nnn = args.r_nnn if args.r_nnn is not None else r2
    if r_nn >= r_nnn:
        die(f"r_nn ({r_nn}) must be smaller than r_nnn ({r_nnn})")
    radii_src = ("auto" if args.r_nn is None and args.r_nnn is None
                 else f"user-set; suggested from the slab: {r1}/{r2}")
    print(f" Radii: r_nn={r_nn} A, r_nnn={r_nnn} A ({radii_src})")

    info, layers = classify_anion_layers(atoms, args.anion, args.layer_tol)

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
        die("No eligible anion site with those --vac-layers")

    if args.host_coord is not None:
        coordination_check(atoms, allowed, r_nn, args.host_cation,
                           allowed_coord=set(args.host_coord), force=args.force)
    else:
        print("  Coordination check skipped (--host-coord not set).")

    z = atoms.positions[:, 2]
    zmid = (z.max() + z.min()) / 2.0
    band = args.face_band

    def face(idx):
        dz = atoms.positions[idx, 2] - zmid
        return "top" if dz > band else ("bottom" if dz < -band else "mid")

    perms = symmetry_permutations(atoms, args.symprec)
    dedup_method = "exact_spglib_symmetry" if perms else "distance_depth_fingerprint"
    n_symops = len(perms) if perms else 0
    print(f"  Deduplication method: {dedup_method}")
    if perms:
        print(f"  Symmetry operations: {n_symops} (symprec {args.symprec})")

    # 1. Precomputed per-site tables (faces, NN/NNN shells, pair distances)
    face_of = {v: face(v) for v in allowed}
    shell_cache = {v: shells_for_vacancy(atoms, v, r_nn, r_nnn, args.host_cation)
                   for v in allowed}
    row_of = {v: k for k, v in enumerate(allowed)}
    need_dist = args.min_vac_dist > 0 and args.nvac > 1
    if need_dist:
        pos_a = atoms.positions[allowed]
        _, Dm = get_distances(pos_a, pos_a, cell=atoms.cell, pbc=atoms.pbc)
    need_bonds = args.max_bonds_lost is not None and args.nvac > 1
    P = np.asarray(perms, dtype=np.int64) if perms else None

    # 2. Stream the candidate vacancy sets: physical filters, then exact
    #    symmetry dedup of the survivors (first occurrence is kept).
    vac_combos, seen_vac = [], set()
    n_filtered = 0
    n_scanned = 0
    total_scan = math.comb(len(allowed), args.nvac)
    report_scan = max(10000, total_scan // 100)
    t_scan = time.time()
    for combo in itertools.combinations(allowed, args.nvac):
        n_scanned += 1
        if n_scanned % report_scan == 0:
            el = time.time() - t_scan
            print(f"\r  scanning combinations {n_scanned}/{total_scan} "
                  f"({100 * n_scanned / total_scan:.1f}%)  passed={n_filtered}  "
                  f"unique={len(vac_combos)}  {int(el)}s   ", end="", flush=True)

        faces = {face_of[i] for i in combo}
        if args.mode == "same_face" and len(faces - {"mid"}) > 1:
            continue
        if args.mode == "both_faces" and not {"top", "bottom"} <= faces:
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
                    if n_lost > args.max_bonds_lost:
                        bad = True
                        break
                if bad:
                    break
            if bad:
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

    print(f" Eligible anion sites: {len(allowed)}  |  "
          f"vacancy combinations (filtered): {n_filtered}")
    if perms:
        print(f"  Vacancy sets after symmetry dedup: {len(vac_combos)} "
              f"(from {n_filtered})")

    # 3. Provenance and output setup
    provenance = [
        f"# generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"# command: {' '.join(sys.argv)}",
        f"# ase={__import__('ase').__version__} "
        f"spglib={spglib.__version__ if HAVE_SPGLIB else 'NO'}",
        f"# dedup={dedup_method} symprec={args.symprec}",
        f"# n_symops={n_symops} red_per_vac={args.red_per_vac}",
        f"# r_nn={r_nn} r_nnn={r_nnn} layer_tol={'auto' if args.layer_tol is None else args.layer_tol}",
        f"# slab_centered=yes vacuum={vacuum:.2f}A",
    ]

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

            strata = []
            for n_nn in range(0, n_red + 1):
                n_nnn = n_red - n_nn
                if n_nn > len(nn_pool) or n_nnn > len(nnn_pool):
                    continue
                if args.red_shell == "nn" and n_nnn > 0:
                    continue
                if args.red_shell == "nnn" and n_nn > 0:
                    continue
                if args.red_shell == "nnn_pref" and n_nn > args.nvac:
                    continue
                if args.red_shell == "nnn_strict" and n_nn > 0:
                    continue
                strata.append((n_nn, n_nnn))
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
                    lab = canonical_label(combo, red, perms)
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
                        args.host_cation, args.proxy_cation, args.anion
                    )
                    write_config_info(
                        os.path.join(cfg_dir, "config_info.txt"),
                        atoms, provenance, name,
                        os.path.abspath(args.poscar), args.nvac,
                        mode_tag=args.mode, pair_type=pair, dedup_hash=h,
                        counts=counts, host=args.host_cation,
                        proxy=args.proxy_cation, anion=args.anion,
                        vac_combo=combo, info_layers=info, face_fn=face,
                        red_sites=red, red_labels=labels,
                        shell_pools=shell_map, proxy_written=proxy_written,
                        constraints=cons,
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
