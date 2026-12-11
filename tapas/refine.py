"""Refinement mode.

Read a config_info.txt produced by a previous general run, fix the
vacancy set, and exhaustively enumerate all reduced-cation distributions
compatible with it. Three optional reductions (physical constraint,
local-symmetry deduplication, pair-type sampling) can be combined on
top of the global canonical-label dedup.
"""

import itertools
import math
import os
import time

import numpy as np
from ase.geometry import get_distances

from .common import die, warn, stable_hash, get_dopants, Progress
from .fixed_set import load_fixed_vacancy_set
from .symmetry import symmetry_permutations, canonical_label
from .io import write_config, write_config_info, provenance_header


def _symmetry_diagnostic(perms, vac_indices, pool):
    """Print |G|, |Stab(vac_set)| and the pool orbits under the stabiliser.

    |Stab(vac_set)| controls how much global dedup is mathematically possible
    for this canonical vacancy set.
    """
    vac_set = frozenset(vac_indices)
    stab_perms = [p for p in perms
                  if frozenset(int(p[v]) for v in vac_indices) == vac_set]
    n_stab = len(stab_perms)
    print(f"  |G| = {len(perms)}  |  |Stab(vac)| = {n_stab}  "
          f"|  orbit vac = {len(perms) // n_stab if n_stab else '?'}")

    pool_set = set(pool)
    remaining = set(pool)
    pool_orbits = []
    while remaining:
        seed = min(remaining)
        orb = {seed}
        grew = True
        while grew:
            grew = False
            for x in list(orb):
                for p in stab_perms:
                    img = int(p[x])
                    if img in pool_set and img not in orb:
                        orb.add(img)
                        grew = True
        pool_orbits.append(orb)
        remaining -= orb
    n_singleton = sum(1 for o in pool_orbits if len(o) == 1)
    max_orb = max(len(o) for o in pool_orbits) if pool_orbits else 0
    print(f"  Pool orbits under Stab(vac): {len(pool_orbits)} "
          f"(singletons={n_singleton}, max orbit={max_orb})")
    if n_stab == 1:
        warn("Stab(vac_set) trivial: no global exact dedup available. "
             "Options: --balanced (physical constraint) or "
             "--balanced --dedup-local (local-symmetry approximation).")


def _canonical_local_pairs(red_per_vac, vac_indices, per_vac_pool, stab_per_vac):
    """Per vacancy, the canonical sets of `red_per_vac` reduced sites chosen from
    its own pool under Stab(vac_i) (--dedup-local + --balanced)."""
    print("\n  [APPROX] --dedup-local + --balanced: canonical pairs of "
          f"{red_per_vac} reduced sites per vacancy under Stab(vac_i), "
          "cartesian product.\n")
    canonical_pairs_per_vac = []
    raw_local_product = 1
    total_local_reduction = 1
    for v in vac_indices:
        pool_v = sorted(per_vac_pool[v])
        stab_v = stab_per_vac[v]
        seen_local = {}
        for pair in itertools.combinations(pool_v, red_per_vac):
            best = None
            for pm in stab_v:
                trans = tuple(sorted(int(pm[c]) for c in pair))
                if best is None or trans < best:
                    best = trans
            if best not in seen_local:
                seen_local[best] = pair
        pairs_v = list(seen_local.values())
        raw_pairs = math.comb(len(pool_v), red_per_vac)
        print(f"  vac {v:4d}: pool={len(pool_v)}, |Stab(vac_i)|={len(stab_v)}, "
              f"canonical pairs={len(pairs_v)}/{raw_pairs} "
              f"(reduction {100*(1-len(pairs_v)/raw_pairs):.0f}%)")
        canonical_pairs_per_vac.append(pairs_v)
        raw_local_product *= raw_pairs
        total_local_reduction *= len(pairs_v)
    print(f"  Local canonical product: {total_local_reduction:,} "
          f"(from {raw_local_product:,} raw, "
          f"reduction {100*(1-total_local_reduction/raw_local_product):.1f}%)")
    return canonical_pairs_per_vac


def _trim_pair_types(n_keep, vac_indices, pools, canonical_pairs_per_vac):
    """--pair-samples-per-type: keep only `n_keep` canonical pairs per pair type
    (NN-NN, NN-NNN, NNN-NNN) per vacancy. Modifies the list in place."""
    print(f"\n  [STRONG APPROX] --pair-samples-per-type={n_keep}: keeping only N "
          "representatives per pair type (NN-NN, NN-NNN, NNN-NNN) per vacancy.\n")
    product_after = 1
    for i, v in enumerate(vac_indices):
        nn_set = pools[v][0]
        by_type = {}
        for pair in canonical_pairs_per_vac[i]:
            type_key = tuple(sorted(("NN" if c in nn_set else "NNN") for c in pair))
            by_type.setdefault(type_key, []).append(pair)
        trimmed = []
        summary = []
        for tk in sorted(by_type.keys()):
            ps = by_type[tk]
            kept = ps[:n_keep]
            trimmed.extend(kept)
            summary.append(f"{'-'.join(tk)}: {len(kept)}/{len(ps)}")
        print(f"  vac {v:4d}: {', '.join(summary)}  ->  "
              f"{len(trimmed)} pairs (from {len(canonical_pairs_per_vac[i])})")
        canonical_pairs_per_vac[i] = trimmed
        product_after *= len(trimmed)
    print(f"  Product after pair-type sampling: {product_after:,}")


def _combos_iterator(args, pool, n_red, vac_indices, per_vac_pool,
                     canonical_pairs_per_vac, stab_per_vac):
    """Generator function iterating the reduced-cation sets of the active modes."""

    def local_config_label(red):
        """Per-vacancy canonical local pattern tuple, used when --dedup-local
        is active without --balanced."""
        red_set = set(red)
        per_vac_labels = []
        for v in vac_indices:
            local = tuple(sorted(red_set & per_vac_pool[v]))
            best = None
            for pm in stab_per_vac[v]:
                trans = tuple(sorted(int(pm[c]) for c in local))
                if best is None or trans < best:
                    best = trans
            per_vac_labels.append(best if best is not None else local)
        return tuple(per_vac_labels)

    def combos_iter():
        if args.dedup_local and args.balanced:
            seen_sets = set()
            for chunk in itertools.product(*canonical_pairs_per_vac):
                flat = tuple(sorted(set().union(*[set(c) for c in chunk])))
                if len(flat) != n_red:
                    continue
                if flat in seen_sets:
                    continue
                seen_sets.add(flat)
                yield flat
            return
        if args.dedup_local:
            seen_labels = set()
            for red in itertools.combinations(pool, n_red):
                lab = local_config_label(red)
                if lab in seen_labels:
                    continue
                seen_labels.add(lab)
                yield red
            return
        if args.balanced:
            seen_sets = set()
            pools_sorted = [sorted(per_vac_pool[v]) for v in vac_indices]
            for chunk in itertools.product(
                *[itertools.combinations(p, args.red_per_vac) for p in pools_sorted]
            ):
                flat = tuple(sorted(set().union(*[set(c) for c in chunk])))
                if len(flat) != n_red:
                    continue
                if flat in seen_sets:
                    continue
                seen_sets.add(flat)
                yield flat
            return
        yield from itertools.combinations(pool, n_red)

    return combos_iter


def run_refine(args):
    """Exhaustively enumerate reduced-cation distributions for a fixed
    vacancy set read from a config_info.txt, with optional physical and
    local-symmetry reductions."""
    fixed = load_fixed_vacancy_set(args)
    atoms, n_vac, vac_indices, pools = fixed.atoms, fixed.n_vac, fixed.vac_indices, fixed.pools
    prov, poscar_path = fixed.prov, fixed.poscar_path

    union_nn, union_nnn = fixed.union_nn, fixed.union_nnn
    pool = sorted(union_nn | union_nnn)

    n_red = args.red_per_vac * n_vac
    total_raw = math.comb(len(pool), n_red)
    print(f"  Reduced-cation pool: {len(pool)} sites  "
          f"(NN={len(union_nn)}, NNN_excl={len(union_nnn)})")
    print(f"  Exhaustive combinations: C({len(pool)},{n_red}) = {total_raw:,}")

    if total_raw > 2_000_000 and not (args.balanced or args.dedup_local):
        warn(f"{total_raw:,} raw combinations: the exhaustive enumeration may be impractical. "
             "Consider --balanced / --dedup-local, or `tapas cluster -k K` to pick K representative "
             "arrangements with sample fractions.")
    if len(pool) < n_red:
        die(f"Pool size ({len(pool)}) < required reduced cations ({n_red})")

    perms = symmetry_permutations(atoms, args.symprec)
    P = np.asarray(perms) if perms else None
    dedup = ("exact_point_group" if getattr(args, "nanoparticle", False) else "exact_spglib") \
        if perms else "none"
    n_symops = len(perms) if perms else 0
    print(f"  Deduplication: {dedup}")
    if perms and prov.get("n_symops") not in (None, n_symops):
        warn(f"|G| = {n_symops} differs from {prov['n_symops']} recorded in "
             "config_info.txt; canonical labels will not match the general run.")
    if perms:
        _symmetry_diagnostic(perms, vac_indices, pool)

    out_dir = args.out or (args.refine.rstrip("/\\") + "_refined")
    if not args.dry_run:
        os.makedirs(out_dir, exist_ok=True)

    vac_combo = tuple(vac_indices)
    pos = atoms.positions

    provenance = provenance_header(
        args, dedup, n_symops, after=[f"# refinement_source={os.path.abspath(args.refine)}"])
    summary_rows = provenance + [
        "config_id,red_sites,red_shell_labels,pair_type,dedup_label_hash"
    ]

    per_vac_pool = {v: (pools[v][0] | pools[v][1]) for v in vac_indices}

    if args.dedup_local and not perms:
        die("--dedup-local requires spglib symmetry operations")

    canonical_pairs_per_vac = None
    stab_per_vac = None
    if args.dedup_local:
        stab_per_vac = {v: [p for p in perms if int(p[v]) == v] for v in vac_indices}

    if args.dedup_local and args.balanced:
        canonical_pairs_per_vac = _canonical_local_pairs(
            args.red_per_vac, vac_indices, per_vac_pool, stab_per_vac)
        if args.pair_samples_per_type is not None:
            _trim_pair_types(args.pair_samples_per_type, vac_indices, pools,
                             canonical_pairs_per_vac)
    elif args.dedup_local:
        print("\n  [APPROX] --dedup-local without --balanced: dedup by local pattern "
              "(red ∩ pool_v) canonized under Stab(vac_i), combined per vacancy.\n")
        for v in vac_indices:
            print(f"  vac {v:4d}: pool={len(per_vac_pool[v])}, "
                  f"|Stab(vac_i)|={len(stab_per_vac[v])}")

    combos_iter = _combos_iterator(args, pool, n_red, vac_indices, per_vac_pool,
                                   canonical_pairs_per_vac, stab_per_vac)

    # Progress reporting: the number of candidates is only known in advance for the
    # plain enumeration; with --balanced it is the length of a deduplicated product
    # that would have to be generated twice just to be counted, so it is counted on the fly.
    total_known = not args.balanced
    if args.balanced:
        mode_name = "--dedup-local + --balanced" if args.dedup_local else "--balanced"
        print(f"  {mode_name}: candidate configurations are counted while they are generated")
    elif args.dedup_local:
        print(f"  --dedup-local: iterating C({len(pool)},{n_red})={total_raw:,} combos "
              f"and deduplicating by local label on the fly")

    # Optional reduced-cation / reduced-cation distance filter
    if args.min_red_dist > 0:
        pool_arr = np.array(pool)
        _, D_pool = get_distances(pos[pool_arr], pos[pool_arr],
                                  cell=atoms.cell, pbc=atoms.pbc)
        pool_idx_of = {p_atom: i for i, p_atom in enumerate(pool)}

    def passes_dist_filter(red):
        if args.min_red_dist <= 0:
            return True
        idxs = [pool_idx_of[c] for c in red]
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                if D_pool[idxs[i], idxs[j]] < args.min_red_dist:
                    return False
        return True

    # NN/NNN pools as read, for the config_info output
    shell_pools = {v: (pools[v][0], pools[v][1]) for v in vac_indices}

    seen = set()
    cid = 0
    n_filtered_dist = 0
    t0 = time.time()
    progress = Progress()
    report_every = max(1, total_raw // 400) if total_known else 5000
    n_iter = 0

    for i_raw, red in enumerate(combos_iter()):
        n_iter = i_raw + 1
        if i_raw % report_every == 0 or (total_known and i_raw == total_raw - 1):
            elapsed = time.time() - t0
            rate = (i_raw + 1) / elapsed if elapsed > 0 else 0
            if total_known:
                eta = (total_raw - i_raw - 1) / rate if rate > 0 else 0
                progress(f"  {i_raw+1:,}/{total_raw:,} "
                         f"({100*(i_raw+1)/total_raw:.1f}%)  unique={cid}  "
                         f"{rate:.0f}/s  ETA {eta:.0f}s   ",
                         force=i_raw == total_raw - 1)
            else:
                progress(f"  {i_raw+1:,} candidates  unique={cid}  {rate:.0f}/s   ")

        if not passes_dist_filter(red):
            n_filtered_dist += 1
            continue

        if perms:
            lab = canonical_label(vac_combo, red, P)
        else:
            lab = (tuple(sorted(vac_combo)), tuple(sorted(red)))
        h = stable_hash(lab)
        if h in seen:
            continue
        seen.add(h)

        labels = ["NN" if c in union_nn else "NNN" for c in red]
        pair = "-".join(sorted(labels))
        name = f"cfg_{cid:05d}"

        if not args.dry_run:
            cfg_dir = os.path.join(out_dir, name)
            proxy_written, counts, cons = write_config(
                atoms, list(vac_combo), list(red), cfg_dir,
                args.host_cation, args.proxy_cation, args.anion, get_dopants(args),
            )
            write_config_info(
                os.path.join(cfg_dir, "config_info.txt"),
                atoms, provenance, name,
                os.path.abspath(poscar_path), n_vac,
                mode_tag="refinement_exhaustive", pair_type=pair, dedup_hash=h,
                counts=counts, host=args.host_cation,
                proxy=args.proxy_cation, anion=args.anion,
                vac_combo=vac_combo, info_layers=None, face_fn=None,
                red_sites=red, red_labels=labels,
                shell_pools=shell_pools, proxy_written=proxy_written,
                constraints=cons, dopants=get_dopants(args),
            )

        summary_rows.append(
            f"{name},{'|'.join(map(str, red))},{'|'.join(labels)},{pair},{h}"
        )
        cid += 1

    if not args.dry_run:
        with open(os.path.join(out_dir, "summary.csv"), "w") as f:
            f.write("\n".join(summary_rows) + "\n")

    if not total_known:
        total_raw = n_iter
    removed = total_raw - cid - n_filtered_dist
    progress.end()
    print(f"\nUnique configurations: {cid}"
          + ("  [dry-run, no folders written]" if args.dry_run
             else f"\n-> {out_dir}/"))
    print(f"From {total_raw:,} raw combinations: "
          f"{n_filtered_dist:,} filtered by --min-red-dist, "
          f"{removed:,} removed by symmetry/local dedup "
          f"({100*(removed+n_filtered_dist)/max(total_raw,1):.1f}% total reduction)")
