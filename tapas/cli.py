"""Command-line interface of TAPAS (Topology-Aware Polaron Arrangement Sampler).

Symmetry-aware enumeration of oxygen-vacancy / reduced-cation configurations in slabs.

Three operating modes:

(A) GENERAL ENUMERATION (default). Enumerate every symmetry-inequivalent vacancy
    set compatible with the user-selected anion layers and physical filters
    (--nvac, --mode, --vac-layers, --min-vac-dist, --min/--max-bonds-lost), and for
    each unique vacancy set stratify-sample reduced-cation (polaron) distributions
    across the NN+NNN pool, optionally restricted to a specific shell choice
    (--red-shell). Vacancy sets are deduplicated exactly under the pristine slab
    space group (spglib); reduced-cation distributions are deduplicated with the
    same canonical label applied to the full (vac, red) config.

(B) REFINEMENT (--refine CFG_DIR). Read a config_info.txt produced by a previous
    general run, fix the vacancy set, and exhaustively enumerate all reduced-cation
    distributions compatible with that vacancy set (no sampling, no cap). Three
    optional reductions can be combined on top of the global canonical-label dedup:
        --balanced                  enforce the physical constraint that each
                                    vacancy donates its 2 polarons to its own
                                    NN+NNN pool (rejects cross-vacancy migrated
                                    configs).
        --dedup-local               deduplicate under each vacancy's own
                                    stabiliser Stab(vac_i) instead of (or on top
                                    of) the full-slab stabiliser Stab(vac_set);
                                    local-symmetry approximation that recovers
                                    reductions when Stab(vac_set) is trivial.
        --pair-samples-per-type N   requires --dedup-local + --balanced; keep
                                    only N canonical pair representatives per
                                    pair-type class (NN-NN, NN-NNN, NNN-NNN) per
                                    vacancy. Strong approximation that assumes
                                    energetics are dominated by pair type.

(C) CLUSTER (--cluster K, with --refine CFG_DIR). For a fixed vacancy
    set whose reduced-cation arrangements C(N, 2*n_vac) are too many to enumerate or
    to run, sample them (stratified by NN/NNN, local-neutrality filter), describe each
    with a permutation-invariant descriptor, cluster it (K-means in PCA space) and keep
    one representative per cluster with its sample fraction. Coverage is checked with independent
    hold-out samples. If the admissible arrangements are few enough (--exhaustive-max, estimated
    first) all of them are enumerated, deduplicated by symmetry and clustered with exact weights
    instead of sampled. The size of the space after each reduction step is printed (funnel).
    The vacancy set, pristine slab and NN/NNN pools are read from the config_info.txt of
    --refine CFG_DIR.

DOPED STRUCTURES (--dopant SYM [SYM ...], any mode, slabs and nanoparticles). The
structure contains a non-reducible substituent cation (e.g. Zr in Zr-doped CeO2). It is
never a polaron site, but it counts as a cation when the radii are calibrated, the
coordination is checked and the anion depth of a nanoparticle is found, and it is part
of the structure whose symmetry operations deduplicate the configurations. In --cluster
the distance of each polaron to its nearest dopant is one block of the descriptor. config_info.txt lists the distances from every vacancy and polaron
to each dopant; the option is recorded in the provenance header and read back by
--refine and --cluster.

NANOPARTICLES (--nanoparticle, any mode). The input is an isolated particle in a box
(vacuum in the three directions) instead of a slab. It is centred and handled without
periodic boundaries; the anion sites are tagged surf / subsurf / inner_N by their depth
below the surface (from the host-anion coordination, so --vac-layers works as for slabs);
--mode, --face-band and --layer-tol, which describe the top/bottom faces and z layers of
a slab, do not apply. In --refine and --cluster the option is read back from the
config_info.txt of the general run.

Output in all modes: one subfolder per unique configuration containing POSCAR
(vacancies removed, reduced sites substituted as proxy cation) and config_info.txt
(provenance, vacancy indices with xyz, reduced-cation indices with shell labels
and vacancy distances, per-vacancy NN/NNN pools, proxy indices verified by
coordinate matching, post-DFT control notes). A top-level summary.csv with
provenance header lists every written configuration.
"""

import argparse

from .cluster import run_cluster
from .common import TapasError, die, warn
from .general import run_general
from .refine import run_refine


def parse_args(argv=None):
    """Parse the command-line arguments for both operating modes."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument("poscar", nargs="?",
                   help="pristine slab POSCAR. Required in general mode; "
                        "in --refine mode optional (default: source_poscar from "
                        "config_info.txt).")

    species = p.add_argument_group("Species")
    species.add_argument("--host-cation", default="Ce")
    species.add_argument("--proxy-cation", default="La")
    species.add_argument("--anion", default="O")
    species.add_argument("--dopant", nargs="+", default=None, metavar="SYM",
                   help="non-reducible substituent cation(s) present in the slab (e.g. Zr in "
                        "Zr-doped CeO2). They are never reduced nor polaron candidates; they count "
                        "as cations in the radii calibration and the --host-coord check, break the "
                        "slab symmetry (the symmetry group is that of the doped slab), and their "
                        "distances to every vacancy and polaron are written to config_info.txt, "
                        "and in --cluster the distance of each polaron to its nearest dopant is a "
                        "descriptor feature. In --refine / --cluster read back from config_info.txt")

    general = p.add_argument_group("General mode")
    general.add_argument("--nvac", type=int, default=1,
                   help="[general] number of vacancies per configuration")
    general.add_argument("--mode", choices=["same_face", "both_faces", "all"], default="all",
                   help="[general] vacancy face constraint (slabs; ignored with --nanoparticle)")
    general.add_argument("--vac-layers", default="surf,subsurf",
                   help="[general] comma-separated anion layer groups: "
                        "surf, subsurf, inner")
    general.add_argument("--red-shell", choices=["nn", "nnn", "both", "nnn_pref", "nnn_strict"],
                   default="both",
                   help="[general] reduced-cation shell(s): nn only, nnn only, both, "
                        "nnn_pref (NN <= nvac), nnn_strict (0 NN)")
    general.add_argument("--red-per-vac", type=int, default=None,
                   help="reduced cations produced per vacancy (default: 2; in --refine, "
                        "the value recorded in config_info.txt)")
    general.add_argument("--max-red-combos", type=int, default=25,
                   help="[general] stratified sample budget per vacancy set")
    general.add_argument("--seed", type=int, default=42,
                   help="[general] RNG seed for stratified sampling")
    general.add_argument("--min-vac-dist", type=float, default=0.0,
                   help="[general] minimum vacancy-vacancy distance (A); 0 disables")
    general.add_argument("--max-bonds-lost", type=int, default=None,
                   help="[general] cap on vacancies sharing a NN host cation")
    general.add_argument("--min-bonds-lost", type=int, default=None,
                   help="[general] require that at least one NN host cation loses >= N bonds "
                        "(is shared by >= N vacancies); e.g. 2 = some cation shares two vacancies. "
                        "Combines with --max-bonds-lost")
    general.add_argument("--face-band", type=float, default=0.5,
                   help="[general] half-width of the neutral mid-plane band (A)")
    general.add_argument("--cluster-vac", type=int, default=None, metavar="M",
                   help="[general] do not enumerate the vacancy sets: draw admissible ones at random "
                        "(--vac-samples), cluster them and keep M representatives, with the estimated "
                        "number of sets each stands for (vac_clusters.csv). For many vacancies, where "
                        "the enumeration is impossible; --max-red-combos still sets the "
                        "reduced-cation placements per representative")
    general.add_argument("--vac-samples", type=int, default=100000,
                   help="[general, with --cluster-vac] random admissible vacancy sets drawn "
                        "before clustering")
    general.add_argument("--no-proxy", action="store_true",
                   help="[general] vacancy-only mode: write POSCARs with anions removed, "
                        "no proxy substitution; reduced-cation arguments are ignored")

    shared = p.add_argument_group("Geometry and symmetry (shared)")
    shared.add_argument("--nanoparticle", action="store_true",
                   help="the POSCAR is an isolated nanoparticle in a box, not a slab: centred, "
                        "non-periodic distances, anion depth classes (surf / subsurf / inner_N) "
                        "instead of z layers, no top/bottom faces. In --refine / --cluster it is "
                        "taken from the config_info.txt of the general run")
    shared.add_argument("--r-nn", type=float, default=None,
                   help="first host-anion shell radius (A); auto if omitted")
    shared.add_argument("--r-nnn", type=float, default=None,
                   help="second host-anion shell radius (A); auto if omitted")
    shared.add_argument("--layer-tol", type=float, default=None,
                   help="z threshold to split anion layers; adaptive if omitted "
                        "(slabs; ignored with --nanoparticle)")
    shared.add_argument("--host-coord", type=int, nargs="+", default=None,
                   help="expected host-cation coordination numbers for anion sites "
                        "(e.g. 3 4); skips coord check if omitted")
    shared.add_argument("--symprec", type=float, default=None,
                   help="spglib symmetry tolerance (default: 1e-3; in --refine, the value "
                        "recorded in config_info.txt; raise to 0.01-0.05 for relaxed slabs)")

    refine = p.add_argument_group("Refinement mode (--refine)")
    refine.add_argument("--refine", default=None, metavar="CFG_DIR",
                   help="REFINEMENT mode: path to a folder containing a config_info.txt "
                        "whose vacancy set is to be refined. Enables --balanced, "
                        "--dedup-local, --pair-samples-per-type, --min-red-dist.")
    refine.add_argument("--balanced", action="store_true",
                   help="[refine, off by default] each vacancy contributes exactly red-per-vac polarons "
                        "from its own NN+NNN pool (polaron-vacancy locality constraint). "
                        "In cluster mode this filter is on by default (see --no-balanced)")
    refine.add_argument("--dedup-local", action="store_true",
                   help="[refine, APPROXIMATION] deduplicate under Stab(vac_i) per vacancy "
                        "instead of (or on top of) Stab(vac_set). Valid when energetics "
                        "are dominated by local environments.")
    refine.add_argument("--pair-samples-per-type", type=int, default=None,
                   help="[refine, STRONG APPROXIMATION] with --dedup-local + --balanced, "
                        "keep only N canonical pair representatives per pair type "
                        "(NN-NN, NN-NNN, NNN-NNN) per vacancy. N=1 gives ~3^n_vac configs.")
    refine.add_argument("--min-red-dist", type=float, default=0.0,
                   help="[refine] minimum reduced-cation / reduced-cation distance (A); "
                        "0 disables")

    cluster = p.add_argument_group("Cluster mode (--cluster K, needs --refine)")
    cluster.add_argument("--cluster", type=int, default=None, metavar="K",
                   help="CLUSTER mode: number of representative arrangements. Needs "
                        "--refine CFG_DIR. Reuses --red-shell, --red-per-vac, "
                        "--min-red-dist, --seed, --symprec, --dry-run, --out.")
    cluster.add_argument("--nsamples", type=int, default=100000,
                   help="[cluster] arrangements sampled before clustering")
    cluster.add_argument("--holdout", type=int, default=20000,
                   help="[cluster] fresh independent arrangements used to test the coverage "
                        "of the representatives (0 disables)")
    cluster.add_argument("--exhaustive-max", type=int, default=1000000, metavar="N",
                   help="[cluster] if the admissible arrangements are at most N (estimated first), "
                        "enumerate all of them, deduplicate by symmetry and cluster with exact "
                        "weights instead of sampling (default 1000000; 0 = always sample)")
    cluster.add_argument("--no-balanced", action="store_true",
                   help="[cluster] disable the local-neutrality filter (on by default in cluster mode, "
                              "the counterpart of --balanced in refine mode: every "
                        "vacancy must be able to give its electrons to cations of its own "
                        "NN+NNN shells, without sharing)")
    cluster.add_argument("--no-r2-diagnostic", action="store_true",
                         help="[cluster] skip the Coulomb-proxy variance diagnostic for k/4, k/2, k and 2k "
                              "(about 4 extra K-means fits, most of the run time for 100000 sets)")
    cluster.add_argument("--strata", choices=["quota", "natural"], default="quota",
                   help="[cluster] equal quota per NN-count stratum (default) or pool all the "
                        "unique draws and truncate at random")
    cluster.add_argument("--layer-gap", type=float, default=None,
                   help="[cluster] z gap (A) that starts a new cation layer; default 0.4 x "
                        "nearest cation-cation distance")
    cluster.add_argument("--bin-scale", type=float, default=None,
                   help="[cluster] scale of the descriptor distance bins; default nearest "
                        "cation-cation distance / 3.8 A (CeO2 = 1)")

    out = p.add_argument_group("Output and behaviour")
    out.add_argument("--dry-run", action="store_true",
                   help="count unique configs only; do not write any files")
    out.add_argument("--force", action="store_true",
                   help="continue despite failed coordination checks")
    out.add_argument("--out", default=None,
                   help="output directory (general default: configs_out; "
                        "refine default: <cfg_dir>_refined; cluster default: "
                        "<cfg_dir>_clustered)")

    args = p.parse_args(argv)

    # Mode-specific validation
    if args.cluster is not None:
        pass
    elif args.refine:
        if args.pair_samples_per_type is not None and not (args.dedup_local and args.balanced):
            die("--pair-samples-per-type requires --dedup-local AND --balanced")
    else:
        if args.poscar is None:
            die("POSCAR is required in general mode (not using --refine)")
        if args.nvac < 1:
            die("--nvac must be >= 1")
        if args.cluster_vac is not None and args.cluster_vac < 2:
            die("--cluster-vac must be >= 2")
        if args.min_bonds_lost is not None:
            if args.min_bonds_lost < 1:
                die("--min-bonds-lost must be >= 1")
            if args.max_bonds_lost is not None and args.min_bonds_lost > args.max_bonds_lost:
                die("--min-bonds-lost cannot be larger than --max-bonds-lost")
            if args.nvac == 1:
                warn("--min-bonds-lost needs --nvac > 1 and is ignored with a single vacancy.")
        if (args.balanced or args.dedup_local or args.pair_samples_per_type is not None
                or args.min_red_dist > 0):
            warn("--balanced / --dedup-local / --pair-samples-per-type / --min-red-dist "
                 "are refinement-only and will be ignored in general mode.")

    return args


def main(argv=None):
    """Dispatch to the general, refinement or cluster mode. Returns the exit status."""
    args = parse_args(argv)
    try:
        if args.cluster is not None:
            run_cluster(args)
        elif args.refine:
            run_refine(args)
        else:
            run_general(args)
    except TapasError as e:
        print(f"\n[ERROR] {e}")
        return 1
    return 0
