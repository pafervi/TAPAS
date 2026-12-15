"""Input shared by the refinement and cluster modes: a fixed vacancy set read
from the config_info.txt of a previous run, plus the pristine slab (or
nanoparticle, or bulk crystal)."""

import os
from dataclasses import dataclass, field

from ase.io import read

from .common import die, warn, get_dopants
from .geometry import validate_and_center
from .io import parse_config_info, parse_config_provenance


@dataclass
class FixedVacancySet:
    """Pristine slab, vacancy atom indices and per-vacancy NN/NNN pools."""
    atoms: object
    poscar_path: str
    vacuum: float
    n_vac: int
    vac_indices: list
    pools: dict                      # vacancy index -> (set of NN host atoms, set of NNN host atoms)
    prov: dict = field(default_factory=dict)   # run parameters recorded in config_info.txt

    @property
    def union_nn(self):
        """Host cations in the first shell of at least one vacancy."""
        return set().union(*[self.pools[v][0] for v in self.vac_indices])

    @property
    def union_nnn(self):
        """Host cations only in second shells (first shell takes priority)."""
        return set().union(*[self.pools[v][1] for v in self.vac_indices]) - self.union_nn


def load_fixed_vacancy_set(args):
    """Read `args.refine/config_info.txt` and the pristine slab.

    Fills `args.symprec` and `args.red_per_vac` from the values recorded by the
    run that wrote config_info.txt when they were not given (and warns when a
    given value differs, since canonical labels would then not match), centers
    the slab and prints the system summary. A run that used --nanoparticle
    records it, and `args.nanoparticle` is switched on from that record.
    """
    cfg_info_path = os.path.join(args.refine, "config_info.txt")
    if not os.path.isfile(cfg_info_path):
        die(f"Not found: {cfg_info_path}")

    source_poscar, n_vac, vac_indices, pools = parse_config_info(cfg_info_path, args.anion)

    prov = parse_config_provenance(cfg_info_path)
    for name, fallback in (("symprec", 1e-3), ("red_per_vac", 2)):
        recorded = prov.get(name)
        given = getattr(args, name, None)
        if given is None:
            setattr(args, name, recorded if recorded is not None else fallback)
            print(f"  {name} = {getattr(args, name)} "
                  f"({'from config_info.txt' if recorded is not None else 'default'})")
        elif recorded is not None and given != recorded:
            warn(f"--{name.replace('_', '-')} {given} differs from {recorded} "
                 "recorded in config_info.txt; canonical labels may not match the "
                 "general run.")
    recorded_system = prov.get("system")
    if recorded_system == "nanoparticle" and not getattr(args, "nanoparticle", False):
        args.nanoparticle = True
        print("  system = nanoparticle (from config_info.txt)")
    elif getattr(args, "nanoparticle", False) and recorded_system != "nanoparticle":
        warn("--nanoparticle given, but config_info.txt does not record a nanoparticle run: "
             "its NN/NNN pools were built for a slab.")
    if recorded_system == "bulk" and not getattr(args, "bulk", False):
        args.bulk = True
        print("  system = bulk (from config_info.txt)")
    elif getattr(args, "bulk", False) and recorded_system != "bulk":
        warn("--bulk given, but config_info.txt does not record a bulk run: "
             "its NN/NNN pools were built for a slab.")
    recorded_dopants = prov.get("dopants", ())
    if not get_dopants(args) and recorded_dopants:
        args.dopant = list(recorded_dopants)
        print(f"  dopants = {', '.join(recorded_dopants)} (from config_info.txt)")
    elif get_dopants(args) and set(get_dopants(args)) != set(recorded_dopants):
        warn(f"--dopant {' '.join(get_dopants(args))} differs from the dopants recorded in "
             f"config_info.txt ({', '.join(recorded_dopants) or 'none'}).")
    if args.r_nn is not None or args.r_nnn is not None:
        warn("--r-nn/--r-nnn are ignored in refine and cluster: the NN/NNN pools come from config_info.txt")

    poscar_path = args.poscar or source_poscar
    if poscar_path is None:
        die("source_poscar not in config_info.txt; provide POSCAR as positional argument")
    if not os.path.isfile(poscar_path):
        die(f"POSCAR not found: {poscar_path}\n"
            "  If running on a different machine, pass the pristine POSCAR as positional arg")

    atoms = read(poscar_path)
    nano = getattr(args, "nanoparticle", False)
    bulk = getattr(args, "bulk", False)
    atoms, vacuum = validate_and_center(atoms, args.host_cation, args.proxy_cation,
                                        args.anion, strict=False, nanoparticle=nano,
                                        dopants=get_dopants(args), bulk=bulk)
    print(f"  {'Nanoparticle' if nano else 'Bulk' if bulk else 'Slab'}: "
          f"{atoms.get_chemical_formula()}"
          + ("" if bulk else f"  |  {'smallest vacuum gap' if nano else 'vacuum'}: {vacuum:.2f} A"))
    print(f"  Fixed vacancies ({n_vac}): {args.anion} indices {vac_indices}")
    return FixedVacancySet(atoms, poscar_path, vacuum, n_vac, vac_indices, pools, prov)
