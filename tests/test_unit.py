"""Unit and regression tests for TAPAS (pytest).

    pip install -e .[test,cluster]    # or: pip install pytest scikit-learn
    pytest tests/

The golden counts were produced by the version of the code before the speed and
structure refactoring (same seeds, same flags), so they pin down the behaviour
of every mode. tests/test_examples.sh remains the end-to-end smoke test.
"""

import io
import itertools
import os
import re
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

import tapas
from tapas import cli
from tapas.clustering import cluster_arrangements
from tapas.common import TapasError, die
from tapas.descriptor import Descriptor
from tapas.geometry import layer_tag_allowed, validate_and_center
from tapas.sampling import (ArrangementSpace, _admits_local_matching, admits_local, row_keys,
                            strata_for, waterfill)
from tapas.symmetry import (canonical_label, canonical_sets, stabiliser_site_perms,
                            symmetry_permutations)

ROOT = Path(__file__).resolve().parent.parent
EX01 = ROOT / "examples" / "01_general_enumeration"
EX02 = ROOT / "examples" / "02_refinement"


def run_cli(argv, cwd):
    """Run the command line in-process from `cwd`; return (exit status, stdout)."""
    old = os.getcwd()
    os.chdir(cwd)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            status = cli.main(argv)
    finally:
        os.chdir(old)
    return status, buf.getvalue()


def n_unique(out):
    return int(re.search(r"Unique configurations: (\d+)", out).group(1))


@pytest.fixture(scope="module")
def demo_slab():
    atoms = read(EX01 / "POSCAR_CeO2_110_demo")
    atoms, _ = validate_and_center(atoms, "Ce", "La", "O")
    return atoms


# ---------------------------------------------------------------------------
# package
# ---------------------------------------------------------------------------

def test_version_matches_pyproject():
    text = (ROOT / "pyproject.toml").read_text()
    assert re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1) == tapas.__version__


class _Stream(io.StringIO):
    def __init__(self, tty):
        super().__init__()
        self._tty = tty

    def isatty(self):
        return self._tty


def test_progress_is_log_safe_when_not_a_terminal():
    """Redirected output (SLURM logs): no carriage returns, one line per update, throttled."""
    from tapas.common import Progress
    out = _Stream(False)
    pr = Progress(interval=3600, stream=out)
    pr("  step 1  ")
    pr("  step 2  ")                      # throttled away
    pr("  step 3  ", force=True)          # forced lines are always written
    pr.clear()
    pr.end()
    assert out.getvalue() == "step 1\nstep 3\n"


def test_progress_rewrites_one_line_on_a_terminal():
    from tapas.common import Progress
    out = _Stream(True)
    pr = Progress(stream=out)
    pr("  a ")
    pr("  b ")
    pr.end()
    assert out.getvalue() == "\r  a \r  b \n"
    pr.end()                              # nothing left to finish
    assert out.getvalue() == "\r  a \r  b \n"


def test_cli_output_has_no_carriage_returns_when_piped():
    status, out = run_cli(G + ["--nvac", "2", *ALL], EX01)
    assert status == 0 and "\r" not in out


def test_die_raises_tapas_error_not_system_exit():
    with pytest.raises(TapasError):
        die("boom")


def test_cli_reports_errors_with_status_1(tmp_path):
    status, out = run_cli(["refine", str(tmp_path / "missing")], tmp_path)
    assert status == 1 and "[ERROR] Not found" in out


# ---------------------------------------------------------------------------
# symmetry
# ---------------------------------------------------------------------------

def reference_permutations(atoms, symprec):
    """Per-atom loop implementation the vectorised one replaced."""
    import spglib
    numbers = atoms.get_atomic_numbers()
    frac = atoms.get_scaled_positions(wrap=True)
    sym = spglib.get_symmetry((atoms.cell.array, frac, numbers), symprec=symprec)
    L = atoms.cell.array
    out = []
    for R, t in zip(sym["rotations"], sym["translations"]):
        new = (frac @ R.T + t) % 1.0
        perm = np.full(len(atoms), -1, dtype=int)
        ok = True
        for i in range(len(atoms)):
            delta = frac - new[i]
            delta -= np.round(delta)
            dcart = np.linalg.norm(delta @ L, axis=1)
            j = int(dcart.argmin())
            if dcart[j] > max(symprec * 10, 1e-3) or numbers[j] != numbers[i]:
                ok = False
                break
            perm[i] = j
        if ok and len(set(perm.tolist())) == len(atoms):
            out.append(perm)
    return out


@pytest.mark.parametrize("symprec", [1e-3, 1e-2])
def test_symmetry_permutations_match_reference(demo_slab, symprec):
    new = symmetry_permutations(demo_slab, symprec)
    ref = reference_permutations(demo_slab, symprec)
    assert len(new) == len(ref) > 1
    assert all((a == b).all() for a, b in zip(new, ref))


def test_canonical_label_is_invariant_and_matches_loop(demo_slab):
    perms = symmetry_permutations(demo_slab, 0.01)
    P = np.asarray(perms)
    rng = np.random.default_rng(0)
    O = [a.index for a in demo_slab if a.symbol == "O"]
    Ce = [a.index for a in demo_slab if a.symbol == "Ce"]

    def loop_label(vac, red):
        best = None
        for p in perms:
            lab = (tuple(sorted(int(p[v]) for v in vac)), tuple(sorted(int(p[c]) for c in red)))
            if best is None or lab < best:
                best = lab
        return best

    for _ in range(50):
        vac = rng.choice(O, 2, replace=False)
        red = rng.choice(Ce, 4, replace=False)
        lab = canonical_label(vac, red, P)
        assert lab == loop_label(vac, red) == canonical_label(vac, red, perms)   # array or list
        g = perms[rng.integers(len(perms))]
        assert canonical_label(g[vac], g[red], P) == lab                         # symmetry-equivalent


def test_canonical_sets_agree_with_canonical_label_orbits():
    rng = np.random.default_rng(1)
    sp = np.array([rng.permutation(10) for _ in range(5)])
    S = np.sort(np.argsort(rng.random((50, 10)), axis=1)[:, :3], axis=1)
    C = canonical_sets(S, sp)
    for s, c in zip(S, C):
        orbit = [tuple(sorted(p[s])) for p in sp] + [tuple(s)]
        assert tuple(c) == min(orbit)


def test_stabiliser_site_perms_identity_always_present(demo_slab):
    perms = symmetry_permutations(demo_slab, 0.01)
    O = [a.index for a in demo_slab if a.symbol == "O"]
    Ce = np.array([a.index for a in demo_slab if a.symbol == "Ce"])
    sp = stabiliser_site_perms(perms, O[:2], Ce)
    assert any((row == np.arange(len(Ce))).all() for row in sp)


# ---------------------------------------------------------------------------
# sampling primitives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("V,per", [(4, 10), (6, 12), (8, 14), (8, 18)])
def test_hall_filter_equals_matching(V, per):
    rng = np.random.default_rng(V * 100 + per)
    N, r = 44, 2
    SH = np.zeros((V, N), bool)
    for v in range(V):
        SH[v, rng.choice(N, per, replace=False)] = True
    S = np.sort(np.argsort(rng.random((1500, N)), axis=1)[:, :r * V], axis=1)
    a, b = admits_local(S, SH, r), _admits_local_matching(S, SH, r)
    assert (a == b).all()


def test_hall_filter_keeps_both_outcomes():
    rng = np.random.default_rng(5)
    V, N, r = 8, 44, 2
    SH = np.zeros((V, N), bool)
    for v in range(V):
        SH[v, rng.choice(N, 18, replace=False)] = True
    S = np.sort(np.argsort(rng.random((1500, N)), axis=1)[:, :r * V], axis=1)
    keep = admits_local(S, SH, r)
    assert 0 < keep.sum() < len(S)            # the comparison above is not trivial


@pytest.mark.parametrize("shell", ["both", "nn", "nnn", "nnn_pref", "nnn_strict"])
def test_strata_rules(shell):
    n_nn, n_nnn, K, V = 7, 9, 6, 3
    got = strata_for(n_nn, n_nnn, K, V, shell)
    want = []
    for k in range(K + 1):
        if k > n_nn or K - k > n_nnn:
            continue
        if shell == "nn" and K - k > 0:
            continue
        if shell in ("nnn", "nnn_strict") and k > 0:
            continue
        if shell == "nnn_pref" and k > V:
            continue
        want.append(k)
    assert got == want and len(got) > 0


def test_waterfill_quota():
    take = waterfill(np.array([2, 100, 100, 5]), 40)
    assert take.sum() == 40 and take[0] == 2 and take[3] == 5
    assert sorted(take[1:3]) == [16, 17]          # the 33 left are shared equally


@pytest.mark.parametrize("N", [44, 70])        # bitmask path and bytes path
def test_row_keys_match_tuple_sets(N):
    rng = np.random.default_rng(N)
    A = np.sort(np.argsort(rng.random((300, N)), axis=1)[:, :5], axis=1)
    B = np.concatenate([A[:100], np.sort(np.argsort(rng.random((100, N)), axis=1)[:, :5], axis=1)])
    got = np.isin(row_keys(A, N), row_keys(B, N))
    seen = {tuple(r) for r in B}
    assert (got == np.array([tuple(r) in seen for r in A])).all()
    assert len(row_keys(A[:0], N)) == 0


def test_layer_tag_allowed():
    keys = ["surf", "inner"]
    assert layer_tag_allowed("surf_top", keys) and layer_tag_allowed("inner_3", keys)
    assert not layer_tag_allowed("subsurf_top", keys)       # "subsurf" does not start with "surf"


# ---------------------------------------------------------------------------
# descriptor and clustering on a small synthetic system
# ---------------------------------------------------------------------------

def synthetic(N=14, V=2, seed=0):
    rng = np.random.default_rng(seed)
    cat = np.column_stack([rng.random(N) * 12, rng.random(N) * 12,
                           np.repeat(np.arange(2) * 3.0, N // 2) + rng.random(N) * 0.1])
    vac = np.column_stack([rng.random(V) * 12, rng.random(V) * 12, rng.random(V) * 3])
    NN = np.zeros((V, N), bool)
    NNN = np.zeros((V, N), bool)
    for v in range(V):
        ch = rng.choice(N, 9, replace=False)
        NN[v, ch[:4]] = True
        NNN[v, ch[4:]] = True
    return cat, np.diag([12.0, 12.0, 30.0]), vac, NN, NNN & ~NN


def test_descriptor_is_permutation_invariant():
    cat, cell, vac, NN, NNN = synthetic()
    desc = Descriptor(cat, cell, vac, NN, NNN, 2)
    S = np.sort(np.argsort(np.random.default_rng(2).random((40, 14)), axis=1)[:, :4], axis=1)
    X, coul = desc(S)
    X2, coul2 = desc(S[:, ::-1].copy())          # same sets, other column order
    assert np.allclose(X, X2) and np.allclose(coul, coul2)
    assert X.shape[1] == sum(desc.block_sizes)


def test_exhaustive_mode_enumerates_every_admissible_set():
    cat, cell, vac, NN, NNN = synthetic()
    kw = dict(k=5, holdout=0, seed=1, log=lambda *a: None)
    res = cluster_arrangements(cat, cell, vac, NN, NNN, 2, exhaustive_max=10**6, **kw)
    assert res["exhaustive"]
    space = ArrangementSpace(Descriptor(cat, cell, vac, NN, NNN, 2).Dcc, NN, NNN, 2)
    brute = [c for c in itertools.combinations(range(14), 4)]
    ok = admits_local(np.array(brute), NN | NNN, 2)
    assert res["wt"].sum() == ok.sum() == res["total_weight"]
    assert len(res["reps"]) == 5 and res["sizes"].sum() == ok.sum()
    assert space.ks == res["ks"]


def test_r2_diagnostic_flag_does_not_change_the_result():
    cat, cell, vac, NN, NNN = synthetic(N=20, V=3, seed=4)
    kw = dict(nsamples=300, k=8, holdout=100, seed=3, exhaustive_max=0, log=lambda *a: None)
    a = cluster_arrangements(cat, cell, vac, NN, NNN, 2, **kw)
    b = cluster_arrangements(cat, cell, vac, NN, NNN, 2, r2_diagnostic=False, **kw)
    assert a["r2"] and not b["r2"]
    for key in ("S", "labels", "reps", "sizes"):
        assert np.array_equal(a[key], b[key])


# ---------------------------------------------------------------------------
# command line: golden counts of every mode (pre-refactoring behaviour)
# ---------------------------------------------------------------------------

G = ["enumerate", "POSCAR_CeO2_110_demo", "--host-coord", "3", "4", "--r-nn", "2.6", "--r-nnn", "4.8",
     "--max-red-combos", "15", "--seed", "42", "--symprec", "0.01", "--dry-run"]
ALL = ["--vac-layers", "surf,subsurf,inner"]

GENERAL = [
    ("ex01", ["--nvac", "2", "--mode", "all", *ALL, "--red-shell", "both",
              "--min-vac-dist", "3.5", "--max-bonds-lost", "1"], 190),
    ("both_faces", ["--nvac", "2", "--mode", "both_faces", *ALL], 226),
    ("same_face", ["--nvac", "2", "--mode", "same_face", "--vac-layers", "surf,subsurf"], 79),
    ("one_vacancy", ["--nvac", "1", *ALL], 32),
    ("no_proxy", ["--nvac", "2", "--no-proxy", *ALL], 33),
    ("shell_nn", ["--nvac", "2", "--red-shell", "nn", *ALL], 315),
    ("shell_nnn", ["--nvac", "2", "--red-shell", "nnn", *ALL], 90),
    ("shell_nnn_pref", ["--nvac", "2", "--red-shell", "nnn_pref", *ALL], 373),
    ("shell_nnn_strict", ["--nvac", "2", "--red-shell", "nnn_strict", *ALL], 90),
    ("three_vacancies", ["--nvac", "3", *ALL, "--min-vac-dist", "3.5"], 1223),
    ("min_bonds_lost", ["--nvac", "2", *ALL, "--min-vac-dist", "3.5", "--min-bonds-lost", "2"], 156),
]


@pytest.mark.parametrize("name,flags,expected", GENERAL, ids=[g[0] for g in GENERAL])
def test_general_mode_counts(name, flags, expected):
    status, out = run_cli(G + flags, EX01)
    assert status == 0 and n_unique(out) == expected


R = ["refine", "input_cfg/", "--poscar", "POSCAR_CeO2_110_demo", "--symprec", "0.01", "--dry-run"]
REFINE = [
    ("balanced_local", ["--balanced", "--dedup-local"], 160),
    ("balanced", ["--balanced"], 360),
    ("local", ["--dedup-local"], 347),
    ("plain", [], 495),
    ("pair_samples", ["--balanced", "--dedup-local", "--pair-samples-per-type", "1"], 7),
]


@pytest.mark.parametrize("name,flags,expected", REFINE, ids=[r[0] for r in REFINE])
def test_refine_mode_counts(name, flags, expected):
    status, out = run_cli(R + flags, EX02)
    assert status == 0 and n_unique(out) == expected


def test_cluster_mode_exhaustive_and_sampling(tmp_path):
    base = ["cluster", "input_cfg/", "-k", "6", "--poscar", "POSCAR_CeO2_110_demo", "--symprec", "0.01"]
    status, out = run_cli(base + ["--seed", "42", "--out", str(tmp_path / "exh")], EX02)
    assert status == 0 and "[mode] exhaustive: all 360 admissible sets" in out
    w = np.load(tmp_path / "exh" / "samples.npz")["weights"]
    assert w.sum() == 360
    status, out = run_cli(base + ["--nsamples", "400", "--holdout", "100", "--exhaustive-max", "0",
                                  "--no-r2-diagnostic", "--out", str(tmp_path / "samp")], EX02)
    assert status == 0 and "[mode] sampling" in out and "[kmeans] k=" not in out
    assert len(list((tmp_path / "samp").glob("cfg_*"))) == 6


def test_written_files_end_with_newline(tmp_path):
    status, _ = run_cli(R[:-1] + ["--balanced", "--dedup-local", "--out", str(tmp_path / "o")], EX02)
    assert status == 0
    assert (tmp_path / "o" / "summary.csv").read_text().endswith("\n")
    assert (tmp_path / "o" / "cfg_00000" / "config_info.txt").read_text().endswith("\n")


def test_general_mode_without_spglib_falls_back_to_fingerprints(monkeypatch):
    import tapas.symmetry as sym
    monkeypatch.setattr(sym, "HAVE_SPGLIB", False)
    status, out = run_cli(G + ["--nvac", "1", *ALL], EX01)
    assert status == 0 and "distance_depth_fingerprint" in out and n_unique(out) >= 1


# ---------------------------------------------------------------------------
# Nanoparticles (--nanoparticle)
# ---------------------------------------------------------------------------

def fluorite_cluster(radius=4.0, box=24.0, offset=(0.0, 0.0, 0.0)):
    """Small fluorite-like cluster (Ce within `radius` of a Ce site, every O bonded to at
    least two of them) in a cubic box, optionally shifted and wrapped across the boundary."""
    from ase import Atoms
    a0 = 5.41
    ce = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    ox = np.array([[x, y, z] for x in (.25, .75) for y in (.25, .75) for z in (.25, .75)])
    cells = np.array(list(itertools.product(range(-3, 3), repeat=3)))
    C = np.array([(c + t) * a0 for t in cells for c in ce])
    O = np.array([(c + t) * a0 for t in cells for c in ox])
    C = C[np.linalg.norm(C, axis=1) < radius]
    O = O[(np.linalg.norm(O[:, None] - C[None], axis=2) < 2.5).sum(1) >= 2]
    atoms = Atoms(["Ce"] * len(C) + ["O"] * len(O), positions=np.vstack([C, O]),
                  cell=[box] * 3, pbc=True)
    atoms.positions += box / 2 + np.asarray(offset)
    atoms.wrap()
    return atoms


@pytest.fixture(scope="module")
def np_poscar(tmp_path_factory):
    from ase.io import write
    d = tmp_path_factory.mktemp("np")
    write(d / "POSCAR_NP", fluorite_cluster(offset=(10.0, -9.0, 11.0)), format="vasp")
    return d


def test_nanoparticle_centering_makes_a_non_periodic_particle():
    ref = fluorite_cluster()
    wrapped = fluorite_cluster(offset=(10.0, -9.0, 11.0))            # split by the cell boundary
    centred, gap = validate_and_center(wrapped, "Ce", "La", "O", nanoparticle=True)
    assert not centred.pbc.any() and gap >= 6.0
    # distances are those of the compact particle, not of a wrapped one
    d_ref = np.sort(ref.get_all_distances(mic=False).ravel())
    d_new = np.sort(centred.get_all_distances(mic=False).ravel())
    assert np.allclose(d_ref, d_new, atol=1e-6)
    # the particle sits in the middle of the box
    mid = (centred.positions.max(0) + centred.positions.min(0)) / 2
    assert np.allclose(mid, 12.0, atol=0.5)


def test_nanoparticle_rejects_a_periodic_structure(demo_slab):
    with pytest.raises(TapasError, match="isolated particle"):
        validate_and_center(demo_slab, "Ce", "La", "O", nanoparticle=True)


def test_classify_anion_depth_tags_by_coordination():
    from tapas.geometry import cation_depth_labels, classify_anion_depth, host_indices
    atoms, _ = validate_and_center(fluorite_cluster(), "Ce", "La", "O", nanoparticle=True)
    info, layers = classify_anion_depth(atoms, "Ce", "O", 3.3)
    assert sorted(info) == host_indices(atoms, "O").tolist()
    assert sum(len(l) for l in layers) == 32
    tags = {t for _, t in info.values()}
    assert "surf" in tags and "subsurf" in tags
    for (depth, tag) in info.values():
        assert tag == ("surf" if depth == 0 else "subsurf" if depth == 1 else f"inner_{depth}")
    assert layer_tag_allowed("surf", ["surf"]) and not layer_tag_allowed("subsurf", ["surf"])
    labels = cation_depth_labels(atoms, "Ce", "O", 3.3)
    assert len(labels) == 13 and labels.min() == 0


def test_nanoparticle_general_mode_counts_and_symmetry(np_poscar):
    flags = ["enumerate", "POSCAR_NP", "--nanoparticle", "--nvac", "1", "--dry-run"]
    status, out = run_cli(flags, np_poscar)
    assert status == 0 and "Nanoparticle: Ce13O32" in out
    n_sym = int(re.search(r"Symmetry operations: (\d+)", out).group(1))
    m = re.search(r"Vacancy sets after symmetry dedup: (\d+) \(from (\d+)\)", out)
    assert n_sym > 1 and int(m.group(1)) < int(m.group(2)) == 32     # the point group is found and used
    # slab-only options are ignored with a warning, and change nothing
    status2, out2 = run_cli(flags + ["--mode", "both_faces"], np_poscar)
    assert status2 == 0 and "ignored with --nanoparticle" in out2 and n_unique(out2) == n_unique(out)
    # the non-periodic run does not depend on where the particle sits in the box
    from ase.io import write
    (np_poscar / "shifted").mkdir(exist_ok=True)
    write(np_poscar / "shifted" / "POSCAR_NP", fluorite_cluster(), format="vasp")
    status3, out3 = run_cli(flags, np_poscar / "shifted")
    assert status3 == 0 and n_unique(out3) == n_unique(out)


def test_nanoparticle_point_group_is_independent_of_box_orientation_and_spglib(monkeypatch):
    """The point group of a particle is found in its own frame: rotating the particle
    inside the box, or not having spglib, does not change the number of operations."""
    from tapas.symmetry import point_group_permutations
    ref, _ = validate_and_center(fluorite_cluster(), "Ce", "La", "O", nanoparticle=True)
    n0 = len(point_group_permutations(ref, 0.05))
    assert n0 == 48                                   # cuboctahedral cluster, Oh
    rot = ref.copy()
    rot.rotate(33.0, (1.0, 2.0, 0.5), center="COM")   # axes no longer along the box
    perms = point_group_permutations(rot, 0.05)
    assert len(perms) == n0
    # the same particle seen by spglib in its box loses most operations
    from tapas.symmetry import symmetry_permutations
    rotp = rot.copy()
    rotp.pbc = True
    assert len(symmetry_permutations(rotp, 0.05)) < n0
    # every operation is a bijection and the set is a group
    P = np.array(perms)
    assert all(len(set(p)) == len(p) for p in P)
    comp = {tuple(P[0][q]) for q in P}
    assert comp == {tuple(p) for p in P}
    import tapas.symmetry as sym
    monkeypatch.setattr(sym, "HAVE_SPGLIB", False)
    assert len(symmetry_permutations(rot, 0.05)) == n0


def test_nanoparticle_without_spglib_still_deduplicates_exactly(np_poscar, monkeypatch):
    import tapas.symmetry as sym
    monkeypatch.setattr(sym, "HAVE_SPGLIB", False)
    status, out = run_cli(["enumerate", "POSCAR_NP", "--nanoparticle", "--nvac", "1", "--dry-run"], np_poscar)
    assert status == 0 and "exact_point_group" in out and n_unique(out) >= 1


def test_nanoparticle_refine_and_cluster_read_the_option_back(np_poscar, tmp_path):
    status, out = run_cli(["enumerate", "POSCAR_NP", "--nanoparticle", "--nvac", "2", "--vac-layers", "surf",
                           "--max-red-combos", "3", "--out", str(tmp_path / "gen")], np_poscar)
    assert status == 0
    cfg = sorted((tmp_path / "gen").glob("cfg_*"))[0]
    info = (cfg / "config_info.txt").read_text()
    assert "# system=nanoparticle" in info and "mode             : nanoparticle" in info
    status, out = run_cli(["refine", str(cfg), "--balanced", "--dry-run"], np_poscar)
    assert status == 0 and "system = nanoparticle (from config_info.txt)" in out
    assert "Nanoparticle: Ce13O32" in out and n_unique(out) >= 1
    status, out = run_cli(["cluster", str(cfg), "-k", "3", "--out", str(tmp_path / "cl")],
                          np_poscar)
    assert status == 0 and "depth classes" in out
    assert len(list((tmp_path / "cl").glob("cfg_*"))) == 3
    # the representatives record the option too, so they can be refined again
    rep = (tmp_path / "cl" / "cfg_00000" / "config_info.txt").read_text()
    assert "# system=nanoparticle" in rep


def bulk_fluorite(n=2):
    """n x n x n supercell of CeO2 (fluorite) as a periodic bulk crystal, Ce first, then O."""
    from ase import Atoms
    a = 5.41
    ce = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    o = [(x, y, z) for x in (.25, .75) for y in (.25, .75) for z in (.25, .75)]
    cell = Atoms(["Ce"] * 4 + ["O"] * 8, scaled_positions=ce + o, cell=[a] * 3, pbc=True)
    return cell.repeat((n, n, n))


@pytest.fixture(scope="module")
def bulk_poscar(tmp_path_factory):
    from ase.io import write
    d = tmp_path_factory.mktemp("bulk")
    at = bulk_fluorite(2)
    order = np.argsort([a.symbol != "Ce" for a in at], kind="stable")
    write(d / "POSCAR_BULK", at[order], format="vasp", direct=True)
    return d


def test_bulk_is_returned_periodic_and_unchanged():
    at = bulk_fluorite(2)
    out, vac = validate_and_center(at, "Ce", "La", "O", bulk=True)
    assert vac == 0.0 and out.pbc.all() and np.allclose(out.positions, at.positions)


def test_bulk_tags_every_anion_as_bulk():
    from tapas.geometry import classify_anion_bulk
    info, layers = classify_anion_bulk(bulk_fluorite(1), "O")
    assert len(layers) == 1 and len(layers[0]) == 8
    assert {t for _, t in info.values()} == {"bulk"}
    assert layer_tag_allowed("bulk", ["surf"]) and layer_tag_allowed("bulk", ["inner"])


def test_bulk_general_mode_uses_the_space_group(bulk_poscar):
    flags = ["enumerate", "POSCAR_BULK", "--bulk", "--nvac", "1", "--dry-run"]
    status, out = run_cli(flags, bulk_poscar)
    assert status == 0 and "Bulk: Ce32O64" in out
    m = re.search(r"Vacancy sets after symmetry dedup: (\d+) \(from (\d+)\)", out)
    assert int(m.group(1)) == 1 and int(m.group(2)) == 64          # one O site in fluorite
    # slab-only options are ignored with a warning
    status, out2 = run_cli(flags + ["--mode", "both_faces"], bulk_poscar)
    assert status == 0 and "ignored with --bulk" in out2 and n_unique(out2) == n_unique(out)
    # a slab POSCAR is not a bulk crystal: the vacuum gap is reported
    status, out3 = run_cli(["enumerate", str(EX01 / "POSCAR_CeO2_110_demo"), "--bulk", "--nvac", "1",
                            "--dry-run"], bulk_poscar)
    assert status == 0 and "looks like a slab or a particle" in out3


def test_bulk_rejects_nanoparticle_together(bulk_poscar):
    status, out = run_cli(["enumerate", "POSCAR_BULK", "--bulk", "--nanoparticle", "--dry-run"],
                          bulk_poscar)
    assert status == 1 and "exclude each other" in out


def test_fixed_vac_sets_are_empty_in_every_configuration(bulk_poscar, tmp_path):
    from ase.io import read as aread
    # two fixed O sites (the last two O atoms of the POSCAR) plus one enumerated vacancy
    fixed = ["62", "63"]
    flags = ["enumerate", "POSCAR_BULK", "--bulk", "--fixed-vac", *fixed, "--nvac", "1",
             "--max-red-combos", "3", "--out", str(tmp_path / "gen")]
    status, out = run_cli(flags, bulk_poscar)
    assert status == 0 and "Fixed vacancies: 2 O sites" in out
    cfgs = sorted((tmp_path / "gen").glob("cfg_*"))
    assert cfgs
    for cfg in cfgs:
        info = (cfg / "config_info.txt").read_text()
        assert "n_vacancies      : 3" in info and "# fixed_vac=62,63" in info
        idx = [int(m) for m in re.findall(r"vac O idx=\s*(\d+)", info)]
        assert 62 in idx and 63 in idx and len(idx) == 3
        at = aread(cfg / "POSCAR")
        assert len(at) == 96 - 3                                   # 3 O removed
        assert sum(1 for a in at if a.symbol == "La") == 6        # 2 per vacancy
    # --nvac 0 keeps only the fixed set; without --fixed-vac it is an error
    status, out = run_cli(["enumerate", "POSCAR_BULK", "--bulk", "--fixed-vac", *fixed, "--nvac", "0",
                           "--max-red-combos", "2", "--dry-run"], bulk_poscar)
    assert status == 0 and "Vacancy sets after symmetry dedup: 1" in out
    status, out = run_cli(["enumerate", "POSCAR_BULK", "--bulk", "--nvac", "0", "--dry-run"], bulk_poscar)
    assert status == 1 and "--nvac must be >= 1" in out
    status, out = run_cli(["enumerate", "POSCAR_BULK", "--bulk", "--fixed-vac", "0", "--nvac", "1",
                           "--dry-run"], bulk_poscar)
    assert status == 1 and "is not an O atom" in out


def test_bulk_refine_and_cluster_read_the_option_back(bulk_poscar, tmp_path):
    flags = ["enumerate", "POSCAR_BULK", "--bulk", "--fixed-vac", "63", "--nvac", "0",
             "--max-red-combos", "2", "--out", str(tmp_path / "gen")]
    status, out = run_cli(flags, bulk_poscar)
    assert status == 0
    cfg = sorted((tmp_path / "gen").glob("cfg_*"))[0]
    info = (cfg / "config_info.txt").read_text()
    assert "# system=bulk" in info and "mode             : bulk" in info
    status, out = run_cli(["refine", str(cfg), "--balanced", "--dry-run"], bulk_poscar)
    assert status == 0 and "system = bulk (from config_info.txt)" in out and "Bulk: Ce32O64" in out
    assert n_unique(out) >= 1
    status, out = run_cli(["cluster", str(cfg), "-k", "2", "--no-r2-diagnostic", "--holdout", "0",
                           "--out", str(tmp_path / "cl")], bulk_poscar)
    assert status == 0 and len(list((tmp_path / "cl").glob("cfg_*"))) == 2
    assert "# system=bulk" in (tmp_path / "cl" / "cfg_00000" / "config_info.txt").read_text()


def test_cluster_vac_estimates_the_number_of_vacancy_sets(np_poscar, tmp_path):
    """--cluster-vac: the importance-sampling estimate of the admissible symmetry-unique
    vacancy sets agrees with the exact enumeration, and exactly M representatives
    (admissible, distinct, with sizes adding up to the estimate) are written."""
    base = ["enumerate", "POSCAR_NP", "--nanoparticle", "--nvac", "3", "--min-vac-dist", "3.5",
            "--max-bonds-lost", "1", "--symprec", "0.05", "--max-red-combos", "4"]
    status, out = run_cli(base + ["--dry-run"], np_poscar)
    assert status == 0
    exact = int(re.search(r"Vacancy sets after symmetry dedup: (\d+)", out).group(1))
    status, out = run_cli(base + ["--cluster-vac", "6", "--vac-samples", "20000",
                                  "--out", str(tmp_path / "cv")], np_poscar)
    assert status == 0 and "representative vacancy sets" in out
    est = float(re.search(r"estimated ([0-9.e+]+) symmetry-unique", out).group(1))
    assert abs(est - exact) / exact < 0.15
    lines = [l for l in (tmp_path / "cv" / "vac_clusters.csv").read_text().splitlines()
             if not l.startswith("#")][1:]
    assert len(lines) == 6 and len({l.split(",")[0] for l in lines}) == 6
    assert abs(sum(float(l.split(",")[2]) for l in lines) - est) / est < 1e-3
    assert "# cluster_vac=6" in (tmp_path / "cv" / "summary.csv").read_text()


def test_min_bonds_lost_is_a_subset_of_the_max_bonds_lost_sets():
    """--min-bonds-lost keeps only the vacancy sets in which some cation shares >= N
    vacancies; N = 1 changes nothing, and min > max is refused."""
    base = G + ["--nvac", "2", *ALL, "--min-vac-dist", "3.5"]

    def sets(flags):
        out = run_cli(base + flags, EX01)[1]
        return int(re.search(r"filtered\): (\d+)", out).group(1))

    assert sets(["--min-bonds-lost", "1"]) == sets([])
    assert 0 < sets(["--min-bonds-lost", "2"]) < sets([])
    status, out = run_cli(base + ["--min-bonds-lost", "3", "--max-bonds-lost", "2"], EX01)
    assert status == 1 and "cannot be larger" in out


def test_cluster_vac_honours_min_bonds_lost(np_poscar, tmp_path):
    """The sampler of --cluster-vac enforces --min-bonds-lost by rejection, and its
    estimate of the admissible sets still agrees with the exact enumeration."""
    base = ["enumerate", "POSCAR_NP", "--nanoparticle", "--nvac", "3", "--min-vac-dist", "3.5",
            "--min-bonds-lost", "2", "--symprec", "0.05", "--max-red-combos", "4"]
    status, out = run_cli(base + ["--dry-run"], np_poscar)
    assert status == 0
    exact = int(re.search(r"Vacancy sets after symmetry dedup: (\d+)", out).group(1))
    status, out = run_cli(base + ["--cluster-vac", "6", "--vac-samples", "20000",
                                  "--out", str(tmp_path / "cv")], np_poscar)
    assert status == 0
    est = float(re.search(r"estimated ([0-9.e+]+) symmetry-unique", out).group(1))
    assert abs(est - exact) / exact < 0.15


@pytest.fixture(scope="module")
def zr_poscar(tmp_path_factory):
    """The CeO2(110) demo slab with two Ce replaced by Zr (one in the top and one in the
    next cation layer)."""
    from ase.io import write
    d = tmp_path_factory.mktemp("zr")
    atoms = read(EX01 / "POSCAR_CeO2_110_demo")
    ce = [a.index for a in atoms if a.symbol == "Ce"]
    order = np.argsort(atoms.positions[ce, 2])
    for i in (ce[order[-1]], ce[order[-9]]):
        atoms[i].symbol = "Zr"
    write(d / "POSCAR_zr", atoms, format="vasp", direct=True, sort=True)
    return d


ZR = ["enumerate", "POSCAR_zr", "--host-coord", "3", "4", "--r-nn", "2.6", "--r-nnn", "4.8", "--seed", "42",
      "--symprec", "0.01", "--max-red-combos", "15", "--dopant", "Zr", "--nvac", "2", *ALL,
      "--min-vac-dist", "3.5", "--max-bonds-lost", "1"]


def test_dopant_counts_match_the_zr_doping_script(zr_poscar):
    """Golden numbers of the standalone Zr-doping script this option replaces (same
    flags): the Zr atoms break the symmetry (4 operations), 132 vacancy sets pass the
    filters and 42 are symmetry-unique, 550 configurations at --max-red-combos 15."""
    status, out = run_cli(ZR + ["--dry-run"], zr_poscar)
    assert status == 0 and n_unique(out) == 550
    assert "Vacancy sets after symmetry dedup: 42 (from 132)" in out
    assert "Symmetry operations: 4" in out and "Slab: Ce10Zr2O24" in out


def test_dopant_is_never_reduced_and_is_recorded_for_refine_and_cluster(zr_poscar, tmp_path):
    status, out = run_cli(ZR + ["--nvac", "1", "--out", str(tmp_path / "gen")], zr_poscar)
    assert status == 0
    cfgs = sorted((tmp_path / "gen").glob("cfg_*"))
    for cfg in cfgs:
        poscar = read(cfg / "POSCAR")
        assert poscar.get_chemical_symbols().count("Zr") == 2
        info = (cfg / "config_info.txt").read_text()
        assert "# dopants=Zr" in info and " Zr=2" in info
        # every vacancy and every polaron line carries the distance to both Zr atoms
        for line in info.splitlines():
            if line.lstrip().startswith(("vac O idx", "Ce3+ orig_idx")):
                assert "d(Zr1[idx=" in line and "d(Zr2[idx=" in line
        # polarons are Ce sites only: the Zr atoms are untouched by the La substitution
        assert poscar.get_chemical_symbols().count("La") == 2
    cfg = cfgs[len(cfgs) // 2]
    # --refine and --cluster take the dopant from config_info.txt, no flag needed
    status, out = run_cli(["refine", str(cfg), "--balanced", "--out", str(tmp_path / "ref")],
                          zr_poscar)
    assert status == 0 and "dopants = Zr (from config_info.txt)" in out
    assert "Zr=2" in (tmp_path / "ref" / "cfg_00000" / "config_info.txt").read_text()
    status, out = run_cli(["cluster", str(cfg), "-k", "3", "--out", str(tmp_path / "cl")],
                          zr_poscar)
    assert status == 0 and "dopants = Zr (from config_info.txt)" in out
    assert "# dopants=Zr" in (tmp_path / "cl" / "cfg_00000" / "config_info.txt").read_text()


@pytest.fixture(scope="module")
def zr_np_poscar(tmp_path_factory):
    """The fluorite nanoparticle with its central Ce13 atom replaced by Zr (same lattice)."""
    from ase.io import write
    d = tmp_path_factory.mktemp("zrnp")
    atoms = fluorite_cluster()
    atoms[int(np.argmin(np.linalg.norm(atoms.positions - atoms.positions[:13].mean(0), axis=1)[:13]))
          ].symbol = "Zr"
    write(d / "POSCAR_NP_Zr", atoms, format="vasp")
    return d


def test_dopant_does_not_change_the_nanoparticle_depth_classes(np_poscar, zr_np_poscar):
    """A dopant is a cation for the anion depth: swapping one Ce for Zr in the lattice
    leaves every anion in the same class, with or without --dopant on the pristine run."""
    from tapas.geometry import cation_depth_labels, classify_anion_depth
    pure, _ = validate_and_center(read(np_poscar / "POSCAR_NP"), "Ce", "La", "O", nanoparticle=True)
    doped, _ = validate_and_center(read(zr_np_poscar / "POSCAR_NP_Zr"), "Ce", "La", "O",
                                   nanoparticle=True, dopants=("Zr",))
    a, _ = classify_anion_depth(pure, "Ce", "O", 3.3)
    b, _ = classify_anion_depth(doped, "Ce", "O", 3.3, ("Zr",))
    assert {i: t for i, (_, t) in a.items()} == {i: t for i, (_, t) in b.items()}
    assert len(cation_depth_labels(doped, "Ce", "O", 3.3, ("Zr",))) == 12      # host cations only


def test_dopant_nanoparticle_general_refine_and_cluster(zr_np_poscar, tmp_path):
    base = ["enumerate", "POSCAR_NP_Zr", "--nanoparticle", "--dopant", "Zr", "--nvac", "1", "--symprec", "0.05",
            "--max-red-combos", "4"]
    status, out = run_cli(base + ["--out", str(tmp_path / "gen")], zr_np_poscar)
    assert status == 0 and "Nanoparticle: Ce12Zr1O32" in out and n_unique(out) >= 1
    cfgs = sorted((tmp_path / "gen").glob("cfg_*"))
    info = (cfgs[0] / "config_info.txt").read_text()
    assert "# system=nanoparticle" in info and "# dopants=Zr" in info
    assert read(cfgs[0] / "POSCAR").get_chemical_symbols().count("Zr") == 1
    status, out = run_cli(["refine", str(cfgs[0]), "--balanced", "--dry-run"], zr_np_poscar)
    assert status == 0 and "dopants = Zr (from config_info.txt)" in out
    status, out = run_cli(["cluster", str(cfgs[0]), "-k", "3", "--out", str(tmp_path / "cl")],
                          zr_np_poscar)
    assert status == 0 and "descriptor block" in out
    assert len(list((tmp_path / "cl").glob("cfg_*"))) == 3


def test_descriptor_dopant_block():
    """--dopant adds one block (reduced cations per bin of distance to the nearest dopant)
    to the descriptor; without dopants the descriptor is unchanged."""
    cat, cell, vac, NN, NNN = synthetic(N=20, V=3, seed=5)
    plain = Descriptor(cat, cell, vac, NN, NNN, 2)
    dop_pos = np.array([[0.3, 0.2, float(cat[:, 2].max()) + 2.0]])
    doped = Descriptor(cat, cell, vac, NN, NNN, 2, dopant_pos=dop_pos)
    assert len(doped.block_sizes) == len(plain.block_sizes) + 1
    rng = np.random.default_rng(0)
    S = np.array([sorted(rng.choice(20, 6, replace=False)) for _ in range(5)])
    Xp, cp = plain(S)
    Xd, cd = doped(S)
    assert Xd.shape[1] == Xp.shape[1] + doped.block_sizes[-1]
    assert np.array_equal(Xd[:, :Xp.shape[1]], Xp) and np.array_equal(cd, cp)
    assert (Xd[:, Xp.shape[1]:].sum(1) == 6).all()          # every reduced cation lands in one bin
    assert plain.block_weights().shape[0] == Xp.shape[1]


def test_dopant_cannot_be_the_host():
    with pytest.raises(TapasError, match="host, proxy or anion"):
        validate_and_center(read(EX01 / "POSCAR_CeO2_110_demo"), "Ce", "La", "O", dopants=("Ce",))


def test_cluster_vac_rejects_a_single_cluster(np_poscar):
    status, out = run_cli(["enumerate", "POSCAR_NP", "--nanoparticle", "--nvac", "2",
                           "--cluster-vac", "1", "--dry-run"], np_poscar)
    assert status == 1 and "--cluster-vac must be >= 2" in out


# ---------------------------------------------------------------------------
# subcommands and the deprecated syntax of TAPAS 1.0 (mode chosen by flags)
# ---------------------------------------------------------------------------

LEGACY_AND_NEW = [
    (["P", "--nvac", "2", "--cluster-vac", "5", "--seed", "7", "--dopant", "Zr", "--force"],
     ["enumerate", "P", "--nvac", "2", "--cluster-vac", "5", "--seed", "7", "--dopant", "Zr",
      "--force"]),
    (["P", "--refine", "cfg/", "--balanced", "--dedup-local", "--symprec", "0.01", "--out", "o"],
     ["refine", "cfg/", "--poscar", "P", "--balanced", "--dedup-local", "--symprec", "0.01",
      "--out", "o"]),
    (["--refine", "cfg/", "--dry-run"], ["refine", "cfg/", "--dry-run"]),
    (["P", "--refine", "cfg/", "--cluster", "6", "--nsamples", "500", "--no-balanced",
      "--red-shell", "nn"],
     ["cluster", "cfg/", "-k", "6", "--poscar", "P", "--nsamples", "500", "--no-balanced",
      "--red-shell", "nn"]),
    (["--cluster", "3", "--refine", "cfg/", "--nanoparticle"],
     ["cluster", "cfg/", "--clusters", "3", "--nanoparticle"]),
]


@pytest.mark.parametrize("old,new", LEGACY_AND_NEW, ids=["enumerate", "refine", "refine_no_poscar",
                                                          "cluster", "cluster_nanoparticle"])
def test_subcommands_give_the_same_arguments_as_the_deprecated_syntax(old, new, capsys):
    assert vars(cli.parse_args(old)) == vars(cli.parse_args(new))


def test_deprecated_syntax_still_runs_and_says_how_to_migrate(capfd):
    old_general = ["POSCAR_CeO2_110_demo", *G[2:], "--nvac", "2", *ALL, "--mode", "both_faces"]
    status, out = run_cli(old_general, EX01)                      # `tapas POSCAR ...`
    assert status == 0 and n_unique(out) == 226
    assert "tapas enumerate POSCAR_CeO2_110_demo" in capfd.readouterr().err
    status, out = run_cli(["POSCAR_CeO2_110_demo", "--refine", "input_cfg/", "--symprec", "0.01",
                           "--dry-run", "--balanced", "--dedup-local"], EX02)
    assert status == 0 and n_unique(out) == 160
    err = capfd.readouterr().err
    assert "[DEPRECATED]" in err and "tapas refine input_cfg/ --poscar POSCAR_CeO2_110_demo" in err


def test_subcommands_do_not_print_the_deprecation_notice(capfd):
    status, _ = run_cli(G + ["--nvac", "1", *ALL], EX01)
    assert status == 0 and "[DEPRECATED]" not in capfd.readouterr().err


def test_subcommands_reject_flags_of_other_modes(capsys):
    for argv in (["enumerate", "P", "--balanced"], ["refine", "cfg/", "--nvac", "2"],
                 ["cluster", "cfg/", "-k", "3", "--dedup-local"], ["cluster", "cfg/"]):
        with pytest.raises(SystemExit) as e:
            cli.parse_args(argv)
        assert e.value.code == 2


def test_help_and_version_exit_cleanly(capsys):
    from tapas import __version__
    for argv, text in ((["--help"], "enumerate,refine,cluster"), (["refine", "--help"], "CFG_DIR"),
                       (["--version"], __version__)):
        with pytest.raises(SystemExit) as e:
            cli.parse_args(argv)
        assert e.value.code == 0 and text in capsys.readouterr().out
