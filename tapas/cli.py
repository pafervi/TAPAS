"""Command-line interface of TAPAS (Topology-Aware Polaron Arrangement Sampler).

Symmetry-aware enumeration of oxygen-vacancy / reduced-cation configurations in slabs.

Three operating modes, one subcommand each:

    tapas enumerate POSCAR [options]            (A) general enumeration
    tapas refine CFG_DIR [options]              (B) refinement of one vacancy set
    tapas cluster CFG_DIR -k K [options]        (C) representative arrangements

`tapas SUBCOMMAND --help` lists the options of one mode. The syntax of TAPAS 1.0, where the
mode is chosen by flags (`tapas POSCAR ...`, `tapas POSCAR --refine CFG_DIR`,
`tapas POSCAR --refine CFG_DIR --cluster K`), still works, prints a deprecation warning
and will be removed in TAPAS 2.0.

(A) ENUMERATE (general enumeration). Enumerate every symmetry-inequivalent vacancy
    set compatible with the user-selected anion layers and physical filters
    (--nvac, --mode, --vac-layers, --min-vac-dist, --min/--max-bonds-lost), and for
    each unique vacancy set stratify-sample reduced-cation (polaron) distributions
    across the NN+NNN pool, optionally restricted to a specific shell choice
    (--red-shell). Vacancy sets are deduplicated exactly under the pristine slab
    space group (spglib); reduced-cation distributions are deduplicated with the
    same canonical label applied to the full (vac, red) config.

(B) REFINE (tapas refine CFG_DIR). Read a config_info.txt produced by a previous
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

(C) CLUSTER (tapas cluster CFG_DIR -k K). For a fixed vacancy
    set whose reduced-cation arrangements C(N, 2*n_vac) are too many to enumerate or
    to run, sample them (stratified by NN/NNN, local-neutrality filter), describe each
    with a permutation-invariant descriptor, cluster it (K-means in PCA space) and keep
    one representative per cluster with its sample fraction. Coverage is checked with independent
    hold-out samples. If the admissible arrangements are few enough (--exhaustive-max, estimated
    first) all of them are enumerated, deduplicated by symmetry and clustered with exact weights
    instead of sampled. The size of the space after each reduction step is printed (funnel).
    The vacancy set, pristine slab and NN/NNN pools are read from the config_info.txt of
    CFG_DIR.

DOPED STRUCTURES (--dopant SYM [SYM ...], any subcommand, slabs and nanoparticles). The
structure contains a non-reducible substituent cation (e.g. Zr in Zr-doped CeO2). It is
never a polaron site, but it counts as a cation when the radii are calibrated, the
coordination is checked and the anion depth of a nanoparticle is found, and it is part
of the structure whose symmetry operations deduplicate the configurations. In cluster
mode the distance of each polaron to its nearest dopant is one block of the descriptor.
config_info.txt lists the distances from every vacancy and polaron to each dopant; the option is recorded in the provenance header and read back by
refine and cluster.

NANOPARTICLES (--nanoparticle, any subcommand). The input is an isolated particle in a box
(vacuum in the three directions) instead of a slab. It is centred and handled without
periodic boundaries; the anion sites are tagged surf / subsurf / inner_N by their depth
below the surface (from the host-anion coordination, so --vac-layers works as for slabs);
--mode, --face-band and --layer-tol, which describe the top/bottom faces and z layers of
a slab, do not apply. In refine and cluster the option is read back from the
config_info.txt of the enumerate run.

BULK CRYSTALS (--bulk, any subcommand). The input is a fully periodic crystal (no vacuum)
instead of a slab. There are no faces or layers: every anion site is one group ("bulk"),
selected by any --vac-layers value, distances use the minimum image in the three
directions and the symmetry group is the space group of the cell. In refine and cluster the
option is read back from the config_info.txt of the enumerate run. Use a cell whose
perpendicular heights are at least twice r_nnn, so that a shell does not see the same atom
through two periodic images (a warning is printed otherwise).

FIXED VACANCIES (--fixed-vac IDX [IDX ...], enumerate). Anion sites that are empty in every
configuration, for example the vacancies that define a sub-stoichiometric phase whose
anion sublattice has been completed in the input POSCAR. They are not candidates for
the --nvac vacancies enumerated on top of them (--nvac 0 keeps only the fixed set), they
count as vacancies for the number of reduced cations (--red-per-vac each), the filters
and the symmetry deduplication, and config_info.txt lists all of them, so refine and
cluster treat the whole set as the fixed vacancy set.

Output in all modes: one subfolder per unique configuration containing POSCAR
(vacancies removed, reduced sites substituted as proxy cation) and config_info.txt
(provenance, vacancy indices with xyz, reduced-cation indices with shell labels
and vacancy distances, per-vacancy NN/NNN pools, proxy indices verified by
coordinate matching, post-DFT control notes). A top-level summary.csv with
provenance header lists every written configuration.
"""


import argparse
import sys

from .cluster import run_cluster
from .common import TapasError, die, warn
from .general import run_general
from .refine import run_refine

COMMANDS = ("enumerate", "refine", "cluster")

# ---------------------------------------------------------------------------
# Options, defined once. Each subcommand registers the ones it uses; the syntax of
# TAPAS 1.0 (mode chosen by flags) registers all of them plus --refine / --cluster.
# ---------------------------------------------------------------------------

OPTIONS = {}


def _define(group, *names, **kwargs):
    OPTIONS[names[0]] = (group, names, kwargs)


_define("Species", "--host-cation", default="Ce")
_define("Species", "--proxy-cation", default="La")
_define("Species", "--anion", default="O")
_define("Species", "--dopant", nargs="+", default=None, metavar="SYM",
                   help="non-reducible substituent cation(s) present in the slab (e.g. Zr in "
                        "Zr-doped CeO2). They are never reduced nor polaron candidates; they count "
                        "as cations in the radii calibration and the --host-coord check, break the "
                        "slab symmetry (the symmetry group is that of the doped slab), and their "
                        "distances to every vacancy and polaron are written to config_info.txt, "
                        "and in cluster mode the distance of each polaron to its nearest dopant is a "
                        "descriptor feature. In refine / cluster read back from config_info.txt")
_define("Enumeration (general mode)", "--nvac", type=int, default=1,
                   help="[general] number of vacancies per configuration")
_define("Enumeration (general mode)", "--mode", choices=["same_face", "both_faces", "all"], default="all",
                   help="[general] vacancy face constraint (slabs; ignored with --nanoparticle)")
_define("Enumeration (general mode)", "--vac-layers", default="surf,subsurf",
                   help="[general] comma-separated anion layer groups: "
                        "surf, subsurf, inner")
_define("Enumeration (general mode)", "--max-red-combos", type=int, default=25,
                   help="[general] stratified sample budget per vacancy set")
_define("Enumeration (general mode)", "--min-vac-dist", type=float, default=0.0,
                   help="[general] minimum vacancy-vacancy distance (A); 0 disables")
_define("Enumeration (general mode)", "--max-bonds-lost", type=int, default=None,
                   help="[general] cap on vacancies sharing a NN host cation")
_define("Enumeration (general mode)", "--min-bonds-lost", type=int, default=None,
                   help="[general] require that at least one NN host cation loses >= N bonds "
                        "(is shared by >= N vacancies); e.g. 2 = some cation shares two vacancies. "
                        "Combines with --max-bonds-lost")
_define("Enumeration (general mode)", "--face-band", type=float, default=0.5,
                   help="[general] half-width of the neutral mid-plane band (A)")
_define("Enumeration (general mode)", "--cluster-vac", type=int, default=None, metavar="M",
                   help="[general] do not enumerate the vacancy sets: draw admissible ones at random "
                        "(--vac-samples), cluster them and keep M representatives, with the estimated "
                        "number of sets each stands for (vac_clusters.csv). For many vacancies, where "
                        "the enumeration is impossible; --max-red-combos still sets the "
                        "reduced-cation placements per representative")
_define("Enumeration (general mode)", "--vac-samples", type=int, default=100000,
                   help="[general, with --cluster-vac] random admissible vacancy sets drawn "
                        "before clustering")
_define("Enumeration (general mode)", "--no-proxy", action="store_true",
                   help="[general] vacancy-only mode: write POSCARs with anions removed, "
                        "no proxy substitution; reduced-cation arguments are ignored")
_define("Reduced cations", "--red-shell", choices=["nn", "nnn", "both", "nnn_pref", "nnn_strict"],
                   default="both",
                   help="[general] reduced-cation shell(s): nn only, nnn only, both, "
                        "nnn_pref (NN <= nvac), nnn_strict (0 NN)")
_define("Reduced cations", "--red-per-vac", type=int, default=None,
                   help="reduced cations produced per vacancy (default: 2; in refine and cluster, "
                        "the value recorded in config_info.txt)")
_define("Reduced cations", "--seed", type=int, default=42,
                   help="[general] RNG seed for stratified sampling")
_define("Reduced cations", "--min-red-dist", type=float, default=0.0,
                   help="[refine] minimum reduced-cation / reduced-cation distance (A); "
                        "0 disables")
_define("Geometry and symmetry", "--nanoparticle", action="store_true",
                   help="the POSCAR is an isolated nanoparticle in a box, not a slab: centred, "
                        "non-periodic distances, anion depth classes (surf / subsurf / inner_N) "
                        "instead of z layers, no top/bottom faces. In refine / cluster it is "
                        "taken from the config_info.txt of the general run")
_define("Geometry and symmetry", "--bulk", action="store_true",
                   help="the POSCAR is a fully periodic bulk crystal (no vacuum), not a slab: no "
                        "faces or layers (every anion site is tagged bulk), minimum image in the "
                        "three directions. In refine / cluster it is taken from the "
                        "config_info.txt of the general run")
_define("Enumeration (general mode)", "--fixed-vac", type=int, nargs="+", default=None, metavar="IDX",
                   help="[general] anion atom indices (base 0, in the input POSCAR) that are empty in "
                        "every configuration, e.g. the vacancies of a sub-stoichiometric phase whose "
                        "anion sublattice was completed in the POSCAR. Not candidates for --nvac; they "
                        "count as vacancies for the reduced cations and the dedup; --nvac 0 keeps only "
                        "this set")
_define("Geometry and symmetry", "--r-nn", type=float, default=None,
                   help="first host-anion shell radius (A); auto if omitted")
_define("Geometry and symmetry", "--r-nnn", type=float, default=None,
                   help="second host-anion shell radius (A); auto if omitted")
_define("Geometry and symmetry", "--layer-tol", type=float, default=None,
                   help="z threshold to split anion layers; adaptive if omitted "
                        "(slabs; ignored with --nanoparticle)")
_define("Geometry and symmetry", "--host-coord", type=int, nargs="+", default=None,
                   help="expected host-cation coordination numbers for anion sites "
                        "(e.g. 3 4); skips coord check if omitted")
_define("Geometry and symmetry", "--symprec", type=float, default=None,
                   help="spglib symmetry tolerance (default: 1e-3; in refine and cluster, the value "
                        "recorded in config_info.txt; raise to 0.01-0.05 for relaxed slabs)")
_define("Refinement", "--refine", default=None, metavar="CFG_DIR",
                   help="REFINEMENT mode: path to a folder containing a config_info.txt "
                        "whose vacancy set is to be refined. Enables --balanced, "
                        "--dedup-local, --pair-samples-per-type, --min-red-dist.")
_define("Refinement", "--balanced", action="store_true",
                   help="[refine, off by default] each vacancy contributes exactly red-per-vac polarons "
                        "from its own NN+NNN pool (polaron-vacancy locality constraint). "
                        "In cluster mode this filter is on by default (see --no-balanced)")
_define("Refinement", "--dedup-local", action="store_true",
                   help="[refine, APPROXIMATION] deduplicate under Stab(vac_i) per vacancy "
                        "instead of (or on top of) Stab(vac_set). Valid when energetics "
                        "are dominated by local environments.")
_define("Refinement", "--pair-samples-per-type", type=int, default=None,
                   help="[refine, STRONG APPROXIMATION] with --dedup-local + --balanced, "
                        "keep only N canonical pair representatives per pair type "
                        "(NN-NN, NN-NNN, NNN-NNN) per vacancy. N=1 gives ~3^n_vac configs.")
_define("Cluster", "--cluster", type=int, default=None, metavar="K",
                   help="CLUSTER mode: number of representative arrangements. Needs "
                        "--refine CFG_DIR. Reuses --red-shell, --red-per-vac, "
                        "--min-red-dist, --seed, --symprec, --dry-run, --out.")
_define("Cluster", "--nsamples", type=int, default=100000,
                   help="[cluster] arrangements sampled before clustering")
_define("Cluster", "--holdout", type=int, default=20000,
                   help="[cluster] fresh independent arrangements used to test the coverage "
                        "of the representatives (0 disables)")
_define("Cluster", "--exhaustive-max", type=int, default=1000000, metavar="N",
                   help="[cluster] if the admissible arrangements are at most N (estimated first), "
                        "enumerate all of them, deduplicate by symmetry and cluster with exact "
                        "weights instead of sampling (default 1000000; 0 = always sample)")
_define("Cluster", "--no-balanced", action="store_true",
                   help="[cluster] disable the local-neutrality filter (on by default in cluster mode, "
                              "the counterpart of --balanced in refine mode: every "
                        "vacancy must be able to give its electrons to cations of its own "
                        "NN+NNN shells, without sharing)")
_define("Cluster", "--no-r2-diagnostic", action="store_true",
                         help="[cluster] skip the Coulomb-proxy variance diagnostic for k/4, k/2, k and 2k "
                              "(about 4 extra K-means fits, most of the run time for 100000 sets)")
_define("Cluster", "--strata", choices=["quota", "natural"], default="quota",
                   help="[cluster] equal quota per NN-count stratum (default) or pool all the "
                        "unique draws and truncate at random")
_define("Cluster", "--layer-gap", type=float, default=None,
                   help="[cluster] z gap (A) that starts a new cation layer; default 0.4 x "
                        "nearest cation-cation distance")
_define("Cluster", "--bin-scale", type=float, default=None,
                   help="[cluster] scale of the descriptor distance bins; default nearest "
                        "cation-cation distance / 3.8 A (CeO2 = 1)")
_define("Output and behaviour", "--dry-run", action="store_true",
                   help="count unique configs only; do not write any files")
_define("Output and behaviour", "--force", action="store_true",
                   help="continue despite failed coordination checks")
_define("Output and behaviour", "--out", default=None,
                   help="output directory (general default: configs_out; "
                        "refine default: <cfg_dir>_refined; cluster default: "
                        "<cfg_dir>_clustered)")


SPECIES = ["--host-cation", "--proxy-cation", "--anion", "--dopant"]
OUTPUT = ["--dry-run", "--out"]
MODE_FLAGS = {
    "enumerate": SPECIES + [
        "--nvac", "--mode", "--vac-layers", "--max-red-combos", "--min-vac-dist",
        "--max-bonds-lost", "--min-bonds-lost", "--face-band", "--cluster-vac",
        "--vac-samples", "--no-proxy", "--fixed-vac", "--bulk", "--red-shell", "--red-per-vac", "--seed",
        "--nanoparticle", "--r-nn", "--r-nnn", "--layer-tol", "--host-coord", "--symprec",
        "--force"] + OUTPUT,
    "refine": SPECIES + [
        "--red-per-vac", "--min-red-dist", "--nanoparticle", "--bulk", "--symprec",
        "--balanced", "--dedup-local", "--pair-samples-per-type"] + OUTPUT,
    "cluster": SPECIES + [
        "--red-shell", "--red-per-vac", "--seed", "--min-red-dist", "--nanoparticle", "--bulk",
        "--symprec", "--nsamples", "--holdout", "--exhaustive-max", "--no-balanced",
        "--no-r2-diagnostic", "--strata", "--layer-gap", "--bin-scale"] + OUTPUT,
}


def _add_options(parser, flags):
    """Register `flags` (in the order of OPTIONS, grouped by their group title)."""
    groups = {}
    for flag, (title, names, kwargs) in OPTIONS.items():
        if flag in flags:
            if title not in groups:
                groups[title] = parser.add_argument_group(title)
            groups[title].add_argument(*names, **kwargs)


def _legacy_parser():
    """Parser of the TAPAS 1.0 syntax (mode chosen by flags); also gives the defaults of
    every option, which the subcommands fill in so that the modes see one namespace."""
    p = argparse.ArgumentParser(prog="tapas", allow_abbrev=False)
    p.add_argument("poscar", nargs="?")
    _add_options(p, set(OPTIONS))
    return p


ENUMERATE_HELP = ("Every symmetry-inequivalent vacancy set (with the physical filters) and a "
                  "stratified sample of reduced-cation placements for each.")
REFINE_HELP = "Every reduced-cation placement for one fixed vacancy set (a config_info.txt)."
CLUSTER_HELP = ("K representative reduced-cation arrangements of one fixed vacancy set, "
                "by clustering a permutation-invariant descriptor.")


def _build_parser():
    from . import __version__
    p = argparse.ArgumentParser(
        prog="tapas", description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"tapas {__version__}")
    sub = p.add_subparsers(dest="command", metavar="{enumerate,refine,cluster}")

    def new(name, help_text, usage_note):
        sp = sub.add_parser(name, help=help_text, description=help_text + "\n\n" + usage_note,
                            allow_abbrev=False,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
        return sp

    e = new("enumerate", ENUMERATE_HELP, "See the module description (`tapas --help`) and the README.")
    e.add_argument("poscar", help="pristine slab or nanoparticle POSCAR")
    _add_options(e, MODE_FLAGS["enumerate"])

    for name, text in (("refine", REFINE_HELP), ("cluster", CLUSTER_HELP)):
        sp = new(name, text, "CFG_DIR is a cfg_NNNNN folder written by `tapas enumerate`.")
        sp.add_argument("refine", metavar="CFG_DIR",
                        help="folder with the config_info.txt whose vacancy set is fixed")
        sp.add_argument("--poscar", default=None,
                        help="pristine slab POSCAR (default: source_poscar from config_info.txt)")
        if name == "cluster":
            sp.add_argument("-k", "--clusters", dest="cluster", type=int, required=True,
                            metavar="K", help="number of representative arrangements (>= 2)")
        _add_options(sp, MODE_FLAGS[name])
    return p


def _deprecation_notice(args):
    """Print how to write the same run with the subcommands (stderr, once per run)."""
    if args.cluster is not None:
        new_cmd = f"tapas cluster {args.refine} -k {args.cluster}"
    elif args.refine:
        new_cmd = f"tapas refine {args.refine}" + (f" --poscar {args.poscar}" if args.poscar else "")
    else:
        new_cmd = f"tapas enumerate {args.poscar or 'POSCAR'}"
    print(f"[DEPRECATED] The syntax where flags choose the mode will be removed in TAPAS 2.0. "
          f"Same run: {new_cmd} <your other options>. See `tapas --help`.", file=sys.stderr)


def _check_enumerate(args):
    if args.nvac < 0 or (args.nvac == 0 and not args.fixed_vac):
        die("--nvac must be >= 1 (0 is allowed only with --fixed-vac)")
    if args.fixed_vac and args.cluster_vac is not None:
        die("--cluster-vac cannot be combined with --fixed-vac")
    if args.fixed_vac and len(set(args.fixed_vac)) != len(args.fixed_vac):
        die("--fixed-vac lists an index twice")
    if args.nanoparticle and args.bulk:
        die("--nanoparticle and --bulk exclude each other")
    if args.cluster_vac is not None and args.cluster_vac < 2:
        die("--cluster-vac must be >= 2")
    if args.min_bonds_lost is not None:
        if args.min_bonds_lost < 1:
            die("--min-bonds-lost must be >= 1")
        if args.max_bonds_lost is not None and args.min_bonds_lost > args.max_bonds_lost:
            die("--min-bonds-lost cannot be larger than --max-bonds-lost")
        if args.nvac == 1:
            warn("--min-bonds-lost needs --nvac > 1 and is ignored with a single vacancy.")


def _check_refine(args):
    if args.pair_samples_per_type is not None and not (args.dedup_local and args.balanced):
        die("--pair-samples-per-type requires --dedup-local AND --balanced")


def _parse_legacy(argv):
    """TAPAS 1.0 syntax: `tapas POSCAR [options]`, `... --refine CFG_DIR`, `... --cluster K`."""
    args = _legacy_parser().parse_args(argv)
    if args.cluster is not None:
        pass
    elif args.refine:
        _check_refine(args)
    else:
        if args.poscar is None:
            die("POSCAR is required in general mode (not using --refine)")
        _check_enumerate(args)
        if (args.balanced or args.dedup_local or args.pair_samples_per_type is not None
                or args.min_red_dist > 0):
            warn("--balanced / --dedup-local / --pair-samples-per-type / --min-red-dist "
                 "are refinement-only and will be ignored in general mode.")
    _deprecation_notice(args)
    return args


def parse_args(argv=None):
    """Parse the command line of any mode; returns one namespace with every option.

    `tapas enumerate|refine|cluster ...` is the syntax. A command line that does not start
    with a subcommand is read as the TAPAS 1.0 syntax (deprecated)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "--version"):
        return _parse_legacy(argv)

    parser = _build_parser()
    if not argv:
        parser.print_help()
        sys.exit(2)
    sub_args = parser.parse_args(argv)
    values = vars(sub_args)
    command = values.pop("command")
    args = _legacy_parser().parse_args([])      # defaults of every option
    args.__dict__.update(values)
    if command == "enumerate":
        _check_enumerate(args)
    elif command == "refine":
        _check_refine(args)
    return args


def main(argv=None):
    """Dispatch to the general, refinement or cluster mode. Returns the exit status."""
    try:
        args = parse_args(argv)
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
