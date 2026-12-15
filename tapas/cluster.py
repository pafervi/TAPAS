"""Cluster mode front-end (`tapas cluster CFG_DIR -k K`).

Reads the vacancy set, pristine slab and NN/NNN pools of a TAPAS
config_info.txt (the same input as `tapas refine`), runs
`clustering.cluster_arrangements` on them and writes one cfg_NNNNN folder per
representative plus summary.csv, representatives.xyz, samples.npz and
clusters.png. The algorithm itself lives in `sampling`, `descriptor` and
`clustering`; this module only handles files.
"""

import importlib.util
import os

import numpy as np
from ase.io import write

from .clustering import cluster_arrangements
from .common import die, warn, stable_hash, get_dopants
from .fixed_set import load_fixed_vacancy_set
from .geometry import cation_depth_labels, host_indices, suggest_radii
from .io import write_config, write_config_info, provenance_header
from .plots import plot_clusters
from .symmetry import symmetry_permutations, canonical_label, stabiliser_site_perms

__all__ = ["run_cluster", "cluster_arrangements"]


def _cluster_kwargs(args):
    """Arguments of `cluster_arrangements` taken from the command line."""
    return dict(nsamples=args.nsamples, k=args.cluster, balanced=not args.no_balanced,
                holdout=args.holdout, seed=args.seed, red_shell=args.red_shell,
                min_red_dist=args.min_red_dist, layer_gap=args.layer_gap,
                bin_scale=args.bin_scale, strata=args.strata,
                exhaustive_max=args.exhaustive_max,
                r2_diagnostic=not args.no_r2_diagnostic)


def _write_outputs(args, res, fixed, ce, perms, out_dir, provenance):
    """cfg_NNNNN/ per representative, summary.csv, representatives.xyz, samples.npz, clusters.png.

    ce : atom index of every host cation (cluster-local index -> atom index)
    """
    atoms, poscar_path = fixed.atoms, fixed.poscar_path
    vac_combo = tuple(fixed.vac_indices)
    shell_pools = {v: (fixed.pools[v][0], fixed.pools[v][1]) for v in vac_combo}
    union_nn = fixed.union_nn
    perm_arr = np.asarray(perms) if perms else None

    # structure without the vacancy atoms, for representatives.xyz
    vac_set = set(vac_combo)
    keep = [i for i in range(len(atoms)) if i not in vac_set]
    to_base = {old: new for new, old in enumerate(keep)}
    base_atoms = atoms[keep]

    S, reps, sizes = res["S"], res["reps"], res["sizes"]
    nn_any, layer, nl, K = res["nn_any"], res["layer"], res["nl"], res["K"]
    os.makedirs(out_dir, exist_ok=True)
    header = ("config_id,cluster_size,sample_frac_pct,n_first_shell,n_second_shell_only,per_layer,"
              "coulomb_proxy,red_sites,red_shell_labels,pair_type,dedup_label_hash")
    rows, frames = [], []
    for r, i in enumerate(reps):
        loc = S[i]
        red = [int(ce[j]) for j in loc]
        labels = ["NN" if c in union_nn else "NNN" for c in red]
        n_nn = int(nn_any[loc].sum())
        per_layer = ";".join(str(int((layer[loc] == l).sum())) for l in range(nl))
        frac = 100.0 * sizes[r] / res["total_weight"]
        name = f"cfg_{r:05d}"
        coul = float(res["coul"][i])

        lab = (canonical_label(vac_combo, red, perm_arr) if perms
               else (tuple(sorted(vac_combo)), tuple(sorted(red))))
        h = stable_hash(lab)
        cfg_dir = os.path.join(out_dir, name)
        proxy_written, counts, cons = write_config(atoms, list(vac_combo), list(red), cfg_dir,
                                                   args.host_cation, args.proxy_cation, args.anion,
                                                   get_dopants(args))
        info_path = os.path.join(cfg_dir, "config_info.txt")
        write_config_info(info_path, atoms, provenance, name, os.path.abspath(poscar_path), fixed.n_vac,
                          mode_tag="cluster_representative", pair_type="-".join(sorted(labels)),
                          dedup_hash=h, counts=counts, host=args.host_cation, proxy=args.proxy_cation,
                          anion=args.anion, vac_combo=vac_combo, info_layers=None, face_fn=None,
                          red_sites=red, red_labels=labels, shell_pools=shell_pools,
                          proxy_written=proxy_written, constraints=cons, dopants=get_dopants(args))
        with open(info_path, "a") as fh:
            fh.write(f"\n# CLUSTER REPRESENTATIVE\n# rep={r} cluster_size={int(sizes[r])} "
                     f"sample_frac_pct={frac:.3f} coulomb_proxy={coul:.3f}\n")

        rows.append(f"{name},{sizes[r]},{frac:.3f},{n_nn},{K - n_nn},{per_layer},"
                    f"{coul:.3f},{'|'.join(map(str, red))},{'|'.join(labels)},"
                    f"{'-'.join(sorted(labels))},{h}")
        f = base_atoms.copy()
        tags = np.zeros(len(f), int)
        for c in red:
            tags[to_base[c]] = 1
        f.set_tags(tags)
        f.info.update({"rep": r, "cluster_size": int(sizes[r])})
        frames.append(f)
    with open(os.path.join(out_dir, "summary.csv"), "w") as fh:
        fh.write("\n".join(provenance + ["# funnel: " + l for l in res["funnel"]]
                           + ["# red_sites: atom indices, base 0, in the input structure",
                              header] + rows) + "\n")
    write(os.path.join(out_dir, "representatives.xyz"), frames, format="extxyz")
    np.savez_compressed(os.path.join(out_dir, "samples.npz"), samples=S, labels=res["labels"],
                        reps=reps, weights=res["wt"], cation_atom=ce)
    plot_clusters(res, os.path.join(out_dir, "clusters.png"))
    print(f"\nOutput: {len(reps)} representatives -> {out_dir}/  "
          "(cfg_NNNNN/, summary.csv, representatives.xyz, samples.npz, clusters.png)")


def run_cluster(args):
    """Entry point of the cluster mode."""
    if args.cluster < 2:
        die("-k/--clusters must be >= 2")
    if not args.refine:
        die("cluster mode needs CFG_DIR (a folder with a TAPAS config_info.txt)")
    if importlib.util.find_spec("sklearn") is None:
        die("tapas cluster needs scikit-learn (pip install scikit-learn)")
    if args.red_shell not in ("both", "nn", "nnn", "nnn_pref", "nnn_strict"):
        die(f"Unknown --red-shell {args.red_shell}")
    if args.balanced:
        warn("--balanced is the default in cluster mode (the local-neutrality filter is on); "
             "use --no-balanced to disable it")

    fixed = load_fixed_vacancy_set(args)
    atoms, n_vac, vac_indices, pools = fixed.atoms, fixed.n_vac, fixed.vac_indices, fixed.pools

    ce = host_indices(atoms, args.host_cation)
    col = {int(c): j for j, c in enumerate(ce)}
    NN = np.zeros((n_vac, len(ce)), bool)
    NNN = np.zeros_like(NN)
    for iv, v in enumerate(vac_indices):
        for c in pools[v][0]:
            NN[iv, col[int(c)]] = True
        for c in pools[v][1]:
            NNN[iv, col[int(c)]] = True
    NNN &= ~NN

    perms = symmetry_permutations(atoms, args.symprec)
    n_symops = len(perms) if perms else 0
    site_perms = stabiliser_site_perms(perms, vac_indices, ce)
    kwargs = _cluster_kwargs(args)
    if getattr(args, "nanoparticle", False):
        # isolated particle: plain distances, and the cation depth below the surface
        # replaces the z layers of a slab
        if args.layer_gap is not None:
            warn("--layer-gap is ignored with --nanoparticle (cation depth classes are used)")
        r_nn = (fixed.prov.get("r_nn")
                or suggest_radii(atoms, args.host_cation, args.anion, get_dopants(args))[0])
        kwargs.update(layer_gap=None, periodic=False,
                      layer_labels=cation_depth_labels(atoms, args.host_cation, args.anion, r_nn,
                                                       get_dopants(args)))
    elif getattr(args, "bulk", False):
        # bulk crystal: minimum image in the three directions, no z layers
        if args.layer_gap is not None:
            warn("--layer-gap is ignored with --bulk (there are no layers)")
        kwargs.update(layer_gap=None, periodic="bulk", layer_labels=np.zeros(len(ce), int))
    dopants = get_dopants(args)
    if dopants:
        dop = np.flatnonzero(np.isin(atoms.get_chemical_symbols(), dopants))
        kwargs.update(dopant_pos=atoms.positions[dop])
        print(f"  {len(dop)} dopant atom(s) ({', '.join(dopants)}): the distance of each reduced "
              "cation to its nearest dopant is a descriptor block")
    res = cluster_arrangements(atoms.positions[ce], atoms.cell, atoms.positions[list(vac_indices)],
                               NN, NNN, args.red_per_vac, site_perms=site_perms, **kwargs)
    if args.dry_run:
        print("\n[dry-run] nothing written")
        return

    out_dir = args.out or (args.refine.rstrip("/\\") + "_clustered")
    provenance = provenance_header(
        args, ("exact_point_group" if getattr(args, "nanoparticle", False) else "exact_spglib")
        if perms else "none", n_symops,
        before=[f"# mode=cluster k={args.cluster} nsamples={args.nsamples} seed={args.seed} "
                f"red_shell={args.red_shell} strata={args.strata} balanced={not args.no_balanced} "
                f"min_red_dist={args.min_red_dist} exhaustive_max={args.exhaustive_max} "
                f"red_per_vac={args.red_per_vac}"],
        after=[f"# cluster_source={os.path.abspath(args.refine)}"])
    _write_outputs(args, res, fixed, ce, perms, out_dir, provenance)
