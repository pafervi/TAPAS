# TAPAS: Topology-Aware Polaron Arrangement Sampler

Symmetry-aware enumeration, refinement and clustering of anion-vacancy / reduced-cation configurations in oxide slabs and nanoparticles.

TAPAS generates the set of symmetry-inequivalent configurations obtained by removing `nvac` anion atoms from an oxide slab and placing the resulting reduced cations on candidate host sites around the vacancies. Each configuration is written as a POSCAR with the reduced cations substituted by a **proxy species** (by default `La` for a `Ce`-based host). The proxy imprints the correct local lattice distortion during a force-field pre-relaxation without requiring an electronic-structure description of the localized state. It is substituted back to the host cation before the final DFT calculation, which is outside the scope of this script.

The defaults target fluorite-type oxides such as CeO2 (one O vacancy releases two electrons localizing on two Ce), but `--host-cation`, `--proxy-cation`, `--anion`, and `--red-per-vac` allow the workflow to be applied to other hosts.

## Contents

[Which mode do I need?](#which-mode-do-i-need) ·
[Quick start](#quick-start) ·
[Requirements](#requirements) ·
[Usage](#usage) ·
[How it works](#how-it-works) ·
[Doped structures](#doped-structures---dopant) ·
[Nanoparticles](#nanoparticles---nanoparticle) ·
[Bulk crystals](#bulk-crystals---bulk-and-fixed-vacancies---fixed-vac) ·
[Output format](#output-format) ·
[Arguments](#arguments) ·
[Notes](#notes) ·
[Internals](#internals)

## Which mode do I need?

| You want | Mode | Command |
|---|---|---|
| Every symmetry-inequivalent vacancy set, with a stratified sample of reduced-cation placements for each | **Enumerate** (general) | `tapas enumerate POSCAR_slab --nvac N ...` |
| Every reduced-cation placement for one fixed vacancy set | **Refine** | `tapas refine CFG_DIR` |
| A few representative placements of a fixed vacancy set when the refinement space is too large to enumerate | **Cluster** | `tapas cluster CFG_DIR -k K` |

Typical order: run `enumerate`, pick a configuration, then `refine` it, or `cluster` it when its refinement space is too large. `cluster` reads its vacancy set and shell pools from the same `CFG_DIR` as `refine`. `tapas SUBCOMMAND --help` lists the options of one mode (`python tapas.py ...` and `python -m tapas ...` are equivalent to `tapas ...`). Details of each mode are in [How it works](#how-it-works).

> **Syntax of TAPAS 1.0.** `tapas POSCAR ...`, `tapas POSCAR --refine CFG_DIR` and `tapas POSCAR --refine CFG_DIR --cluster K` (mode chosen by flags) still work and give the same results; they print a deprecation notice on stderr and will be removed in TAPAS 2.0.

For an isolated nanoparticle in a box instead of a slab, add `--nanoparticle` to any of the three modes (see [Nanoparticles](#nanoparticles---nanoparticle)).

The three modes share all utilities (slab centering, radii calibration, spglib symmetry, canonical labels, POSCAR writing with verified proxy indices, `config_info.txt` output).

## Quick start

```bash
git clone https://github.com/pafervi/TAPAS.git
cd TAPAS
pip install -r requirements.txt
```

Or install it as a package (adds the `tapas` command, equivalent to `python tapas.py` and `python -m tapas`; `[cluster]` brings scikit-learn and matplotlib for `tapas cluster`):

```bash
pip install ".[cluster]"
tapas --help
```

The repository ships a small CeO2(110) demo slab. From the repository root, the three modes in dry-run (nothing is written, only the counts are reported):

```bash
cd examples/01_general_enumeration
python ../../tapas.py enumerate POSCAR_CeO2_110_demo \
    --nvac 2 --mode all --vac-layers surf,subsurf,inner --red-shell both \
    --host-coord 3 4 --r-nn 2.6 --r-nnn 4.8 \
    --min-vac-dist 3.5 --max-bonds-lost 1 --max-red-combos 15 \
    --seed 42 --symprec 0.01 --dry-run
# ... Unique configurations: 190

cd ../02_refinement
python ../../tapas.py refine input_cfg/ --poscar POSCAR_CeO2_110_demo \
    --balanced --dedup-local --symprec 0.01 --dry-run
# ... Unique configurations: 160

python ../../tapas.py cluster input_cfg/ -k 6 --poscar POSCAR_CeO2_110_demo --dry-run
# ... [mode] exhaustive: all 360 admissible sets enumerated
```

Those numbers confirm the installation. Remove `--dry-run` to write the `cfg_NNNNN/` folders and `summary.csv`, and run `bash tests/test_examples.sh` for the full smoke test.

## Requirements

- Python >= 3.8
- `numpy`
- `ase`
- `scipy`
- `scikit-learn` (only for `tapas cluster`; `matplotlib` is optional there and only used for `clusters.png`)
- `spglib` (strongly recommended; without it the general-mode deduplication falls back to a distance/depth fingerprint that may merge non-equivalent configurations, and refinement-mode options that rely on local symmetry are disabled)

## Usage

### General mode

**Single vacancy, all layers, exhaustive (small combinatorial space):**

```bash
python tapas.py enumerate POSCAR_slab \
    --host-cation Ce --proxy-cation La --anion O \
    --nvac 1 \
    --mode all \
    --vac-layers surf,subsurf,inner \
    --red-shell both \
    --host-coord 3 4 \
    --r-nn 2.6 --r-nnn 4.8 \
    --symprec 0.01 \
    --out 1vac_la
```

**Multiple vacancies with physical filters and sampling:**

```bash
python tapas.py enumerate POSCAR_slab \
    --host-cation Ce --proxy-cation La --anion O \
    --nvac 3 \
    --mode all \
    --vac-layers surf,subsurf,inner \
    --red-shell both \
    --host-coord 3 4 \
    --r-nn 2.6 --r-nnn 4.8 \
    --min-vac-dist 3.5 \
    --max-bonds-lost 1 \
    --max-red-combos 25 \
    --seed 42 \
    --symprec 0.01 \
    --out 3vac_la
```

**Vacancy-only mode (no proxy substitution):**

```bash
python tapas.py enumerate POSCAR_slab \
    --host-cation Ce --anion O \
    --nvac 2 \
    --mode all \
    --vac-layers surf,subsurf,inner \
    --min-vac-dist 3.5 \
    --max-bonds-lost 1 \
    --symprec 0.01 \
    --no-proxy \
    --out 2vac_novac
```

**Dry run (count only, no folders written):**

```bash
python tapas.py enumerate POSCAR_slab \
    --nvac 2 \
    --vac-layers surf,subsurf,inner \
    --min-vac-dist 3.5 \
    --max-bonds-lost 1 \
    --max-red-combos 25 \
    --seed 42 \
    --dry-run \
    --out 2vac_la
```

**Notes.**

- General mode streams the candidate combinations (filters and symmetry dedup are applied on the fly) and writes `summary.csv` row by row; only the symmetry-unique vacancy sets are held in memory. At the end it reports how many vacancy sets were skipped because their NN/NNN pool was smaller than `red_per_vac * nvac` or had no viable stratum.
- Each subcommand accepts only its own options: `--balanced`, `--dedup-local`, `--pair-samples-per-type` belong to `refine`, `--nsamples` and the other clustering options to `cluster`, and passing them to another subcommand is an error (in the TAPAS 1.0 syntax they were ignored with a warning).

### Refinement mode

**Exhaustive baseline** (no reductions, only global canonical-label dedup):

```bash
python tapas.py refine 3vac_la/cfg_12345/ \
    --poscar POSCAR_slab \
    --symprec 0.01 \
    --out cfg_12345_refined
```

**Physical constraint only:**

```bash
python tapas.py refine 3vac_la/cfg_12345/ \
    --poscar POSCAR_slab \
    --balanced \
    --symprec 0.01 \
    --out cfg_12345_refined
```

**Local-symmetry approximation combined with the physical constraint:**

```bash
python tapas.py refine 3vac_la/cfg_12345/ \
    --poscar POSCAR_slab \
    --balanced --dedup-local \
    --symprec 0.01 \
    --out cfg_12345_refined
```

**Aggressive pair-type reduction (small final count, strong approximation):**

```bash
python tapas.py refine 3vac_la/cfg_12345/ \
    --poscar POSCAR_slab \
    --balanced --dedup-local --pair-samples-per-type 1 \
    --symprec 0.01 \
    --out cfg_12345_refined
```

**POSCAR optional in refinement:** if the `source_poscar` field recorded in `config_info.txt` is accessible from the current working directory, `--poscar` can be omitted:

```bash
python tapas.py refine 3vac_la/cfg_12345/ --balanced --dedup-local
```

**Dry run (count only):**

```bash
python tapas.py refine 3vac_la/cfg_12345/ \
    --poscar POSCAR_slab \
    --balanced --dedup-local \
    --dry-run
```

### Cluster mode

**Representative arrangements of a fixed vacancy set** (pristine slab, vacancies and shell pools from `config_info.txt`):

```bash
python tapas.py cluster 8vac/cfg_00042/ \
    -k 200 --poscar POSCAR_slab --nsamples 100000 --holdout 20000 \
    --out cfg_00042_clustered
```

**Dry run** (funnel, sampling or enumeration, clustering and coverage report, nothing written): add `--dry-run`.

**Notes.**

- `tapas cluster` needs scikit-learn. Its sampling is stratified and uniform within each stratum, not over the whole space, so `sample_frac_pct` describes the sample, not the true population of each cluster; see the cluster section for what it does and does not guarantee.

## How it works

### General mode

#### 1. Input validation and slab centering

The script checks that the POSCAR contains the expected species, detects the vacuum gap along z, and shifts the slab so the vacuum sits at the cell boundary. This ensures layer detection and the top/bottom face assignment are unambiguous.

#### 2. Anion layer detection

Anion atoms are grouped into atomic layers by detecting gaps in their z coordinates. The layer threshold is chosen adaptively (largest jump in the sorted list of pairwise z separations), avoiding a brittle fixed tolerance. Layers are tagged as `surf_top`, `surf_bottom`, `subsurf_top`, `subsurf_bottom`, or `inner_N` depending on their position relative to both slab surfaces. Vacancies are only placed on anion sites belonging to the layers selected by `--vac-layers`.

#### 3. Coordination shells

For each vacancy site, the script computes two coordination shells of the host cation:

- **NN**: host-cation sites within `--r-nn` of the vacancy.
- **NNN**: host-cation sites between `--r-nn` and `--r-nnn`.

Radii are auto-calibrated from the actual anion-to-host-cation distance distribution of the slab if not provided explicitly. The `--host-coord` check verifies that every eligible anion site has an expected number of host-cation neighbors within `--r-nn`, catching mis-set radii before they corrupt the NN/NNN pools.

#### 4. Vacancy combination filtering

All combinations of `nvac` anion sites from the eligible pool are generated and filtered by:

- `--mode`: restricts to vacancies on the same face, on both faces simultaneously, or unrestricted.
- `--min-vac-dist`: discards vacancy sets where any two vacancies are closer than this distance.
- `--max-bonds-lost`: discards vacancy sets where any single host-cation site would lose more than N bonds to vacancies (i.e., is shared by more than N vacancies). This limits the local perturbation per cation.
- `--min-bonds-lost`: the opposite constraint, keeps only vacancy sets where at least one host cation loses N or more bonds (is shared by N or more vacancies); e.g. `2` selects clustered vacancies that share a cation. It combines with `--max-bonds-lost` (min <= max) and is ignored with `--nvac 1`. With `--cluster-vac` it is enforced by rejecting finished draws, so the estimate of the admissible sets stays unbiased but very restrictive values need more `--vac-samples`.

#### 5. Symmetry deduplication of vacancy sets

Vacancy sets are deduplicated first using the symmetry operations of the pristine host slab (via spglib). Two vacancy sets related by a symmetry operation are represented by a single canonical set; only that representative is processed for reduced-cation placement. This is done before sampling to avoid over-counting mirror-equivalent configurations.

#### 6. Stratified sampling of reduced-cation placements

For each symmetry-unique vacancy set, `--red-per-vac * nvac` reduced-cation sites are chosen from the NN+NNN pool. Because the number of placements grows combinatorially with vacancy count, a stratified sampling strategy is used:

1. **Stratify by NN/NNN composition**: a stratum is defined by (n_NN, n_NNN) with n_NN + n_NNN = n_red. For 2 reduced cations these are: (2,0), (1,1), (0,2).
2. **Uniform budget**: the `--max-red-combos` quota is split equally across viable strata. No NN/NNN bias is imposed a priori.
3. **Deterministic per-set seed**: within each stratum, placements are drawn at random with a seed derived from `--seed` combined with a hash of the vacancy set, so results are fully reproducible and independent across sets.
4. If a stratum contains fewer placements than its quota, all of them are taken (exhaustive within that stratum).

The `--red-shell` argument can restrict which strata are considered.

#### 7. Exact deduplication of (vacancy, reduced-cation) pairs

Each (vacancy set, reduced-cation placement) pair is mapped to its canonical label: the lexicographic minimum of (sorted vacancy indices, sorted reduced-cation indices) over all host symmetry operations. Two pairs that differ only by a symmetry operation produce the same canonical label and are merged. This is exact, not approximate.

#### Representative vacancy sets (`--cluster-vac M`)

The number of vacancy sets grows quickly with `--nvac`, and the scan of the combinations stops being possible. With `--cluster-vac M` the sets are not enumerated:

1. Vacancy sets that pass `--min-vac-dist`, `--min-bonds-lost` and `--max-bonds-lost` are drawn at random (`--vac-samples`) by a sequential sampler, the vacancies being chosen one by one among the sites still allowed. Each draw carries the importance weight prod(allowed sites at each step) / n! / samples, so that the weights add up to an estimate of the number of admissible sets.
2. The draws are replaced by their canonical image under the symmetry group and merged; the weight of a set is divided by its orbit size (|G| / |stabiliser|), so the total estimates the number of symmetry-unique admissible sets.
3. Every set is described by features that do not depend on the order of the vacancies nor on the symmetry: number of vacancies in each anion class, histogram of vacancy-vacancy distances, histogram of the first-shell coordination of each vacancy, number of pairs sharing a host cation, number of host cations in the first and first+second shells, radius of gyration. The blocks have equal weight; PCA keeps 95 % of the variance.
4. K-means (`M` clusters, weighted by the importance weights) groups them, and the sampled set nearest to each centroid is the representative of its cluster.

The representatives go through the usual per-set stage (reduced-cation placements with `--max-red-combos`, exact deduplication, POSCAR output). `vac_clusters.csv` lists every representative with its anion classes, the estimated number of vacancy sets it stands for and the percentage of the admissible sets, and the provenance header records `cluster_vac`, `vac_samples` and the estimated total. On a case small enough to enumerate, the estimated total agrees with the exact count (the tests check it); the clustering itself, as any sampling, is a choice of representatives, not a proof of coverage.

```bash
python tapas.py enumerate POSCAR_NP --nanoparticle --nvac 6 --min-vac-dist 3.5 --max-bonds-lost 1 \
       --symprec 0.05 --cluster-vac 500 --max-red-combos 26
```

Note that `--max-red-combos` is split between the NN/NNN strata with an integer division (`K = 2 * nvac` reduced cations have `K + 1` strata at most), so the number of placements per set can be lower than the value requested.

### Refinement mode (`tapas refine CFG_DIR`)

The refinement path is designed to be run *after* the general enumeration and its downstream force-field and DFT screening have identified a specific vacancy set of interest. It takes the `config_info.txt` of that configuration as input, extracts the vacancy indices and the per-vacancy NN/NNN pools, and enumerates reduced-cation distributions exhaustively (no sampling).

#### 1. Parsing the input configuration

The script reads `CFG_DIR/config_info.txt` and extracts:

- the vacancy indices (anion atoms in the original pristine POSCAR, 0-indexed),
- the per-vacancy NN and NNN host-cation pools, as recorded by the generator,
- the path to the source pristine POSCAR (used by default; can be overridden by passing a POSCAR as positional argument).

Pools are **not recomputed from radii**: they are taken verbatim from the input `config_info.txt`, guaranteeing consistency with the pools that defined the original vacancy set.

#### 2. Baseline enumeration

Starting from the union pool `union(NN_i ∪ NNN_i)` across all vacancies, the script enumerates `C(|pool|, red_per_vac × n_vac)` reduced-cation distributions. Each distribution is then deduplicated under the pristine slab space group with the same canonical-label mechanism as the general mode.

#### 3. Symmetry diagnostic

Before enumeration, the script reports:

- `|G|`: number of symmetry operations found by spglib for the pristine slab.
- `|Stab(vac_set)|`: subset of `|G|` that preserves the vacancy set as a set. Only this subgroup can produce exact global deduplication of reduced-cation distributions for the fixed vacancy set.
- Pool orbits under `Stab(vac_set)`: how the pool decomposes into equivalence classes.

If `|Stab(vac_set)| = 1` (common for canonical vacancy representatives selected by the general enumeration), no further exact dedup is possible on top of what the general run already captured.

#### 4. Optional reductions

Three reductions can be combined on top of the baseline canonical-label dedup.

**`--balanced`** enforces a physical constraint: each vacancy contributes exactly `--red-per-vac` reduced cations drawn from its own NN+NNN pool. Rejects distributions where polarons effectively migrate from one vacancy's local environment to another's. This is a model assumption, not a symmetry statement.

**`--dedup-local`** replaces the global canonical label by a per-vacancy local canonical label computed under `Stab(vac_i)`, the stabiliser of each individual vacancy. Formally:

- with `--balanced`: enumerate canonical 2-subset representatives of each vacancy's pool under `Stab(vac_i)`, then take their cartesian product and keep only distinct flat sets.
- without `--balanced`: enumerate all reduced-cation combinations from the union pool and deduplicate by the tuple of per-vacancy local patterns `(red ∩ pool_v)` canonized under `Stab(vac_i)`.

This is an approximation: two configurations that are locally equivalent at every vacancy are grouped even if they are not globally equivalent under `Stab(vac_set)`. The approximation is tightest when the vacancies are well separated and cross-vacancy interactions are small.

**`--pair-samples-per-type N`** (requires `--dedup-local` + `--balanced`): after the local-canonical pair enumeration, group each vacancy's canonical pairs by pair type (NN-NN, NN-NNN, NNN-NNN) and keep only N representatives per type. For N=1 the final count is bounded by `~3^n_vac`, which is the smallest set compatible with the hypothesis that energetics are dominated by pair-type class rather than by the specific atomic choice within a type. This is a stronger approximation than `--dedup-local` alone.

#### 5. Output

As in general mode, one `cfg_NNNNN/` folder per unique configuration under `--out` (default: `<cfg_dir>_refined/`), each containing a `POSCAR` and a `config_info.txt`. A top-level `summary.csv` lists every refined configuration.

### Cluster mode (`tapas cluster CFG_DIR -k K`)

For a fixed vacancy set the number of arrangements of the `K = red_per_vac x n_vac` reduced cations among the `N` host cations is `C(N, K)` (for example `C(44,16) = 4.2e11`). The reduced cations are indistinguishable, so this counts sets, not ordered assignments. Cluster mode reduces this space to `K_rep` representative arrangements, each with the fraction of the sample it stands for (`sample_frac_pct`, the share of the sampled or enumerated arrangements that the cluster contains).

<p align="center">
<img src="docs/cluster_mode.png" alt="Flow of the cluster mode: exact rules, then exhaustive enumeration or sampling depending on the estimated number of admissible sets, then descriptor, clustering and representatives, with the size of the space after each step on a log scale" width="900">
</p>

**Input.** `CFG_DIR`: vacancy indices and NN/NNN pools from a TAPAS `config_info.txt`, pristine slab from `source_poscar` (or `--poscar`). Same input as the refinement mode; geometry and shells are those of the pristine slab.

**Funnel and mode.** Before sampling, the code reports how the space shrinks at each step and prints it again, with the final numbers, at the end of the run (also stored as `# funnel:` lines in `summary.csv`):

```
total C(44,16)                                 4.2e11
inside the NN/NNN pools and strata             4.2e11
after the filters                              ~3e11   (estimated by acceptance rate, +- error)
unique under symmetry (>= admissible / |Stab|) ~3e11 / |Stab|
sampled                                        100000
representatives                                200
```

The number after the filters is exact for small strata and a Monte Carlo estimate otherwise. If the admissible arrangements are at most `--exhaustive-max` (default 1000000), the mode is **exhaustive** instead of sampling: every admissible arrangement is enumerated, the ones related by a symmetry operation that maps the vacancy set onto itself are merged (the orbit size is kept as weight), and the clustering, the sample fractions and the coverage are exact over the whole space (no hold-out is needed). Above that number the mode is **sampling**, as described next. `--exhaustive-max 0` always samples.

**1. Stratified sampling (sampling mode).** Arrangements are drawn with a fixed number `k` of reduced cations in the first shell (NN) of any vacancy and `K - k` in the second-shell-only pool, for every viable `k` (restricted by `--red-shell` as in the general mode). By default every stratum gets the same quota (`--strata quota`; strata with fewer admissible sets give all of them and the others take the rest; `--strata natural` pools all unique draws and truncates at random). Sets are sorted index tuples, so duplicates are removed exactly.

Filters: the local-neutrality filter (on by default, `--no-balanced` disables it) keeps only arrangements in which every vacancy can give its `red_per_vac` electrons to reduced cations of its own NN+NNN shell, without sharing (a bipartite matching, equivalent to `--balanced` in the refinement mode); `--min-red-dist` removes arrangements with two reduced cations closer than the given distance.

**2. Descriptor.** Permutation-invariant, in five blocks of equal importance (six with `--dopant`, see [Doped structures](#doped-structures---dopant)): reduced cations per cation layer; NN and NNN counts per vacancy; histogram of reduced-vacancy distances; histogram of reduced-reduced distances; a Coulomb-like proxy `sum 1/r(e-e) - red_per_vac sum 1/r(e-v)` and the number of adjacent reduced cations. Distances use the minimum image in x and y only (slab with the surface normal along z, as in the rest of TAPAS). If the pristine slab has symmetry operations that map the vacancy set onto itself, the descriptor is computed on the canonical image of each set under those operations, so symmetry-equivalent arrangements share one descriptor and fall in the same cluster. The bin edges are tuned for CeO2 and rescaled by `d_cc / 3.8 A` (`--bin-scale` overrides), where `d_cc` is the median nearest cation-cation distance; cation layers are split at a z gap of `0.4 d_cc` (`--layer-gap`).

**3. Clustering.** Features are standardised, PCA keeps 97 % of the variance, K-means with `K_rep` clusters. The representative is the sample closest to its centroid and the sample fraction is the cluster size over the number of samples. As a diagnostic, the share of the variance of the Coulomb proxy explained by the clusters is printed for `K_rep/4, K_rep/2, K_rep, 2 K_rep`; the proxy is itself a descriptor feature, so this only checks self-consistency and is not an energy validation.

**4. Coverage.** In exhaustive mode the distance to the nearest representative is reported for all configurations. In sampling mode `--holdout` fresh independent arrangements (seed + 1, those already used removed) are projected with the same standardisation and PCA. If their distance to the nearest representative has the same distribution as for the clustered sample, the representatives are not overfitted.

The sample is uniform within each stratum, not over the whole space, and it covers a tiny fraction of `C(N, K)`; what matters is the coverage in descriptor space. The method does not guarantee that the energy is homogeneous inside a cluster, nor that the low-energy tail is densely represented: check both after the downstream calculations, using the extra members stored in `samples.npz` (`labels == c`).

**Output** (`--out`, default `<cfg_dir>_clustered`): one `cfg_NNNNN/` per representative with a `POSCAR` (vacancies removed from the pristine slab, reduced cations substituted by the proxy) and a `config_info.txt` that records the cluster size and sample fraction, `summary.csv` (cluster size, `sample_frac_pct`, NN/NNN counts, per-layer counts, Coulomb proxy, reduced-cation atom indices base 0, labels), `representatives.xyz` (extxyz, reduced cations with tag 1), `samples.npz` (`samples`, `labels`, `reps`, `weights`, `cation_atom`) and `clusters.png`.

## Doped structures (`--dopant`)

For a slab or nanoparticle in which some host cations are replaced by a **non-reducible** cation (e.g. Zr in Zr-doped CeO2), pass its symbol with `--dopant Zr` (several symbols allowed). The POSCAR keeps the dopant atoms; TAPAS treats them as follows:

- A dopant is **never reduced and never a polaron site**: the NN/NNN pools and the reduced-cation placements contain host cations only. `--max-bonds-lost` / `--min-bonds-lost` also count host-cation bonds only.
- Dopants count as **cations** when the radii are auto-calibrated, in the `--host-coord` check, and (with `--nanoparticle`) in the anion depth classes, so the coordination of an anion site is the number of host plus dopant cations within `--r-nn`; swapping a host atom for a dopant on the same lattice does not change the classes.
- In `tapas cluster` the descriptor gets a sixth block: the number of reduced cations in each bin of the distance to their nearest dopant (same bins as the reduced-vacancy histogram). Without dopants the descriptor is unchanged.
- The dopant atoms are part of the structure whose space group deduplicates the configurations, so the symmetry operations of the doped slab are used (usually far fewer than for the pristine slab). Raise `--symprec` if the doped slab is relaxed.
- `config_info.txt` lists the distance from every vacancy and every polaron to each dopant atom (`d(Zr1[idx=N])=...A`), and the composition line includes the dopant. The option is recorded in the provenance header (`# dopants=Zr`) and read back by `refine` and `cluster`.

```bash
python tapas.py enumerate POSCAR_ZrCeO2 --dopant Zr --nvac 2 --vac-layers surf,subsurf,inner \
    --min-vac-dist 3.5 --min-bonds-lost 2 --symprec 0.01
```

## Nanoparticles (`--nanoparticle`)

The default geometry is a periodic slab with vacuum along z. With `--nanoparticle` the POSCAR is read as an **isolated particle in a box**, with vacuum in the three directions, and the pieces of the pipeline that assume a slab are replaced:

| Step | Slab (default) | `--nanoparticle` |
|---|---|---|
| Validation | vacuum gap of at least 6 A along z; the slab is shifted so the vacuum sits at the cell boundary | gap of at least 6 A along **each** cell axis (otherwise the run stops, since the structure is not isolated); the particle is centred in the box, also if it wraps across the boundary |
| Distances | minimum image | plain Euclidean distances (the structure is made non-periodic, so a particle larger than half the box is handled correctly) |
| Anion classes for `--vac-layers` | z layers: `surf_top`, `subsurf_bottom`, `inner_N`, ... | depth below the surface from the host-anion coordination: `surf` (fewer host neighbours within `r_nn` than in the bulk), `subsurf` (fully coordinated, bonded to a host cation that also binds a surface anion), `inner_N` (N host-cation hops from the surface) |
| Faces | `--mode`, `--face-band` (top/bottom) | not applicable: `--mode` is ignored with a warning, every anion site is eligible |
| Cluster-mode descriptor | reduced cations per z layer | reduced cations per depth class (host-cation depth = smallest depth of its bonded anions) |
| Symmetry | space group of the slab (spglib) | point group of the particle, searched in its own frame (independent of how it is oriented in the box and of spglib): every operation that maps the particle onto itself within `--symprec` |

`--vac-layers surf` therefore selects the under-coordinated anions of the whole surface (corners, edges and facets), `surf,subsurf` also the fully coordinated ones just below, and `inner` the rest.

```bash
python tapas.py enumerate POSCAR_NP --nanoparticle --nvac 2 --vac-layers surf,subsurf \
       --min-vac-dist 3.5 --max-bonds-lost 1 --symprec 0.05 --dry-run
```

Practical points:

- A pre-relaxed particle is rarely symmetric to the default `--symprec 1e-3`. The run prints the number of symmetry operations found; if it is 1 (no deduplication), raise `--symprec` (typically `0.01`-`0.1`) until the order of the point group stops changing, and check that the number of unique vacancy sets is the expected one (about the number of sites divided by the order of the group).
- The auto-calibrated `--r-nn` / `--r-nnn` come from the gaps of the host-anion distance histogram and work for a particle as for a slab. The depth classes depend on `r_nn` (it must contain the first coordination shell only).
- The option is recorded in the provenance header of every `config_info.txt` (`# system=nanoparticle`). `refine` and `cluster` read it back, so it does not have to be repeated there.
- The anion coordination of the surface sites is lower than in the bulk by construction, so `--host-coord` (the coordination check of the eligible sites) is normally left unset.

## Bulk crystals (`--bulk`) and fixed vacancies (`--fixed-vac`)

With `--bulk` the POSCAR is read as a **fully periodic crystal** (no vacuum), in any of the three modes:

| Step | Slab (default) | `--bulk` |
|---|---|---|
| Validation | vacuum gap of at least 6 A along z | none; a warning is printed if the cell has an empty gap of 6 A or more (it looks like a slab or a particle) and if a cell height is below `2 x r_nnn` (a shell would see one atom through two periodic images: use a supercell) |
| Distances | minimum image in x and y | minimum image in the three directions |
| Anion classes for `--vac-layers` | z layers | one group, tag `bulk`, selected by any `--vac-layers` value |
| Faces | `--mode`, `--face-band` | not applicable (`--mode` is ignored with a warning) |
| Cluster-mode descriptor | reduced cations per z layer | one layer |
| Symmetry | space group of the slab | space group of the cell (spglib) |

`--fixed-vac IDX [IDX ...]` (enumerate) lists anion atoms (base 0, indices in the input POSCAR) that are **empty in every configuration**: for example the vacancies that define a sub-stoichiometric phase whose anion sublattice has been completed in the POSCAR. The fixed sites are not candidates for the `--nvac` vacancies enumerated on top of them (`--nvac 0` keeps only the fixed set); they count as vacancies for the number of reduced cations (`--red-per-vac` each), for `--min-vac-dist`, `--min/--max-bonds-lost` and for the symmetry deduplication, and `config_info.txt` lists the whole vacancy set, so `refine` and `cluster` treat it as one fixed set. It works for slabs, bulks and nanoparticles.

```bash
# sub-stoichiometric bulk with its O sublattice completed (the last 16 O atoms are the phase vacancies)
python tapas.py enumerate POSCAR_bulk_filled --bulk --fixed-vac 152 153 154 155 156 157 158 159 \
       160 161 162 163 164 165 166 167 --nvac 1 --symprec 0.15 --out sets_extra_vac
python tapas.py cluster sets_extra_vac/cfg_00000 -k 50      # Ce3+ arrangements of that vacancy set
```

The option is recorded in the provenance header (`# system=bulk`, `# fixed_vac=...`); `refine` and `cluster` read `--bulk` back from it.

## Output format

### `summary.csv`

One row per configuration. Header rows document the command, timestamp, library versions, symmetry tolerance and number of symmetry operations (`# n_symops=`), and (in refinement mode) the source configuration. Any downstream step that recomputes canonical labels must use the same `symprec` and obtain the same `n_symops`.

**General mode (default)** columns:

| Column | Description |
|---|---|
| `config_id` | folder name, e.g. `cfg_00042` |
| `vac_sites` | anion atom indices in the original POSCAR (pipe-separated) |
| `vac_tags` | layer tags of each vacancy (pipe-separated) |
| `vac_faces` | face assignment of each vacancy: `top`, `bottom`, or `mid` |
| `vac_xyz` | Cartesian coordinates of each vacancy in the centered slab |
| `proxy_sites` | host-cation indices replaced by the proxy (pipe-separated) |
| `proxy_shell_labels` | `NN` or `NNN` for each proxy site |
| `pair_type` | NN/NNN composition string, e.g. `NN-NNN` |
| `dedup_label` | 16-character sha1 of the canonical label |
| `truncated` | always `no` in this version |

**General mode with `--no-proxy`** columns (vacancy-only):

| Column | Description |
|---|---|
| `config_id` | folder name |
| `vac_sites` | anion atom indices |
| `vac_tags` | layer tags |
| `vac_faces` | `top`, `bottom`, or `mid` |
| `vac_xyz` | vacancy Cartesian coordinates |

**Refinement mode** columns:

| Column | Description |
|---|---|
| `config_id` | folder name |
| `red_sites` | reduced-cation host-cation indices in the original POSCAR (pipe-separated) |
| `red_shell_labels` | `NN` or `NNN` for each reduced-cation site |
| `pair_type` | NN/NNN composition string |
| `dedup_label_hash` | 16-character sha1 of the canonical label |

The vacancy information in refinement mode is identical for every row (fixed vacancy set) and is instead recorded once in the provenance header of `summary.csv` and in each `cfg_NNNNN/config_info.txt`.

### `cfg_NNNNN/POSCAR`

VASP POSCAR with anions removed and reduced-cation sites written as the proxy species. Sorted by species (`sort=True`), fractional coordinates.

### `cfg_NNNNN/config_info.txt`

Human-readable record of the configuration, with:

- provenance (command, timestamp, library versions, deduplication method and tolerance),
- `config_id`, source POSCAR path, number of vacancies, mode tag (`all`, `same_face`, `both_faces`, or `refinement_exhaustive`), pair type, and the canonical deduplication hash,
- composition line in the written POSCAR,
- per-vacancy entries with anion index, layer tag (general mode only), face assignment, host coordination count, and Cartesian coordinates,
- per-reduced-cation entries with host-cation index in the original POSCAR, shell label (`NN` or `NNN`), Cartesian coordinates, and distances to every vacancy (and to every dopant atom with `--dopant`),
- per-vacancy NN and NNN pools (lists of host-cation indices),
- proxy indices in the **written** POSCAR, verified by coordinate matching, in both base-0 and base-1 (VASP) convention,
- post-DFT control checklist.

This file is the input used by the refinement mode to reconstruct the vacancy set and the per-vacancy pools.

## Arguments

### Positional

| Argument | Description |
|---|---|
| `poscar` | Path to the input POSCAR of the pristine slab. Positional in `enumerate`; in `refine` and `cluster` it is the option `--poscar`, optional (defaults to the `source_poscar` field recorded in the input `config_info.txt`). |

### Chemistry

| Argument | Default | Description |
|---|---|---|
| `--host-cation` | `Ce` | Symbol of the host cation that becomes reduced. |
| `--proxy-cation` | `La` | Symbol of the proxy species written in the output POSCARs to represent a reduced cation. |
| `--anion` | `O` | Symbol of the anion. Vacancies are placed on anion sites. |
| `--dopant` | none | One or more non-reducible substituent cations present in the structure (e.g. `Zr`). Never reduced; counted as cations in the radii calibration and the coordination check; their distances to vacancies and polarons are written to `config_info.txt`. Read back in `refine` / `cluster`, where the distance of each polaron to its nearest dopant is a descriptor block. Slabs and nanoparticles. See [Doped structures](#doped-structures---dopant). |
| `--red-per-vac` | `2` | Number of reduced cations produced per vacancy. For CeO2 each O vacancy releases 2 electrons, so the default is 2. In `refine` and `cluster` the default is the value recorded in the input `config_info.txt`. |

### Vacancy selection (general mode)

| Argument | Default | Description |
|---|---|---|
| `--nvac` | `1` | Number of vacancies per configuration (with `--fixed-vac`, enumerated on top of the fixed ones; 0 is then allowed). |
| `--vac-layers` | `surf,subsurf` | Comma-separated list of anion layer groups eligible for vacancies. Valid keys: `surf` (outermost anion layers on both faces), `subsurf` (second anion layer on both faces), `inner` (all remaining layers). |
| `--mode` | `all` | Face constraint for vacancy sets. `all`: no constraint. `same_face`: all vacancies must be on the same face (top or bottom). `both_faces`: the set must include at least one vacancy on each face. Ignored with `--nanoparticle`. |
| `--min-vac-dist` | `0.0` | Minimum vacancy-to-vacancy distance in Angstrom. Vacancy sets with any pair closer than this are discarded. `0` disables the filter. |
| `--cluster-vac` | `None` | Do not enumerate the vacancy sets: draw admissible ones at random (`--vac-samples`), cluster them and keep this many representatives, each with the estimated number of symmetry-unique sets it stands for (`vac_clusters.csv`). For many vacancies, where the enumeration is impossible. See [Representative vacancy sets](#representative-vacancy-sets---cluster-vac-m). |
| `--vac-samples` | `100000` | With `--cluster-vac`: random admissible vacancy sets drawn before clustering. |
| `--max-bonds-lost` | `None` | Maximum number of anion neighbors a single host-cation site may lose. A value of `1` means no host cation is shared by two or more vacancies. Disabled by default. |
| `--min-bonds-lost` | `None` | Minimum number of anion neighbors that at least one host-cation site must lose: some cation must be shared by N or more vacancies. `2` keeps only vacancy sets with a cation shared by two vacancies. Must not exceed `--max-bonds-lost`; ignored with `--nvac 1`. Disabled by default. |

### Coordination shells and radii

| Argument | Default | Description |
|---|---|---|
| `--r-nn` | auto | Cutoff in Angstrom for the first coordination shell (NN). Auto-calibrated from the anion-to-host-cation distance distribution if not set. |
| `--r-nnn` | auto | Cutoff in Angstrom for the second coordination shell (NNN). Auto-calibrated if not set. |
| `--host-coord` | `None` | Expected host-cation coordination numbers for eligible anion sites, e.g. `--host-coord 3 4`. If an anion site has a count outside this set the script aborts with a suggested radius correction (unless `--force`). If not set, the coordination check is skipped. |
| `--red-shell` | `both` | Which coordination shell(s) are candidates for reduced-cation placement. `nn`: NN only. `nnn`: NNN only. `both`: either shell. `nnn_pref`: both shells, but at most `nvac` reduced cations in NN. `nnn_strict`: NNN only (equivalent to `nnn`). |

### Sampling (general mode)

| Argument | Default | Description |
|---|---|---|
| `--max-red-combos` | `25` | Total quota of sampled reduced-cation placements per vacancy set, split uniformly across NN/NNN strata. If a stratum has fewer placements than its share, all are taken. |
| `--seed` | `42` | Base random seed for the stratified sampling. The actual seed per vacancy set is derived from this value combined with a hash of the vacancy set, ensuring reproducibility and independence across sets. |

### Symmetry and layers

| Argument | Default | Description |
|---|---|---|
| `--symprec` | `1e-3` | spglib symmetry tolerance in Angstrom. Raise to `0.01` or `0.05` for pre-relaxed slabs where atomic positions are not exactly on symmetry sites. In `refine` and `cluster` the default is the value recorded in the input `config_info.txt`, so refinement uses the same symmetry group as the general run. |
| `--nanoparticle` | off | The POSCAR is an isolated nanoparticle in a box (vacuum in the three directions), not a slab: centred, non-periodic distances, anion depth classes `surf` / `subsurf` / `inner_N` instead of z layers, no top/bottom faces. Read back from `config_info.txt` in `refine` and `cluster`. See [Nanoparticles](#nanoparticles---nanoparticle). |
| `--bulk` | off | The POSCAR is a fully periodic bulk crystal (no vacuum): no faces or layers (every anion site is tagged `bulk`), minimum image in the three directions. Read back from `config_info.txt` in `refine` and `cluster`. See [Bulk crystals](#bulk-crystals---bulk-and-fixed-vacancies---fixed-vac). |
| `--fixed-vac` | none | `enumerate`: anion atom indices (base 0) that are empty in every configuration (e.g. the vacancies of a sub-stoichiometric phase with its anion sublattice completed in the POSCAR). Not candidates for `--nvac`; counted as vacancies for the reduced cations, the filters and the dedup. `--nvac 0` keeps only this set. |
| `--layer-tol` | auto | z threshold in Angstrom to separate anion layers. Adaptive by default. Ignored with `--nanoparticle` and `--bulk`. |
| `--face-band` | `0.5` | Half-width in Angstrom of the neutral central band along z. Anion sites within this distance of the slab midplane are assigned face `mid` and are not counted as top or bottom for `--mode same_face` / `both_faces`. Ignored with `--nanoparticle`. |

### Refinement mode

| Argument | Default | Description |
|---|---|---|
| `--refine CFG_DIR` | `None` | TAPAS 1.0 syntax only (deprecated): folder with the `config_info.txt` whose vacancy set is to be refined; selects the refinement mode. Now the positional `CFG_DIR` of `tapas refine`. |
| `--balanced` | off | Physical constraint (the cluster mode has the same filter, on by default, disabled with `--no-balanced`): each vacancy contributes exactly `--red-per-vac` reduced cations drawn from its own NN+NNN pool. Rejects cross-vacancy migrated distributions. |
| `--dedup-local` | off | Approximate local-symmetry deduplication under each vacancy's individual stabiliser `Stab(vac_i)` instead of (or on top of) the full-slab stabiliser `Stab(vac_set)`. Recovers reductions when `Stab(vac_set)` is trivial, at the cost of grouping configurations that are locally but not globally equivalent. Requires spglib. |
| `--pair-samples-per-type` | `None` | Strong approximation: after `--dedup-local` + `--balanced`, keep only N canonical pair representatives per pair-type class (NN-NN, NN-NNN, NNN-NNN) per vacancy. For N=1 the final count is bounded by `~3^n_vac`. |
| `--min-red-dist` | `0.0` | Minimum reduced-cation / reduced-cation distance in Angstrom. Distributions with any pair closer than this are discarded. `0` disables the filter. |

### Cluster mode

| Argument | Default | Description |
|---|---|---|
| `-k`, `--clusters` | required | Number of representative arrangements of `tapas cluster` (`--cluster K` with `--refine CFG_DIR` in the deprecated TAPAS 1.0 syntax). Also uses `--red-shell`, `--red-per-vac`, `--min-red-dist`, `--seed`, `--symprec`, `--dry-run` and `--out`. |
| `--nsamples` | `100000` | Arrangements sampled before clustering (sampling mode). |
| `--exhaustive-max` | `1000000` | Enumerate all admissible arrangements when their estimated number is at most this (`0` = always sample). |
| `--holdout` | `20000` | Fresh independent arrangements for the coverage test (`0` disables). |
| `--no-balanced` | off | Disable the local-neutrality filter (on by default in cluster mode; it is the counterpart of the refinement-mode `--balanced`, which is off by default). |
| `--no-r2-diagnostic` | off | Skip the logged Coulomb-proxy variance explained for `k/4, k/2, k, 2k`. It does not change the representatives and removes about four of the K-means fits, which dominate the run time for 100000 sets. |
| `--strata` | `quota` | `quota`: equal quota per NN-count stratum; `natural`: pool all unique draws and truncate at random. |
| `--layer-gap` | auto | z gap (A) that starts a new cation layer; default `0.4 x d_cc`. |
| `--bin-scale` | auto | Scale of the descriptor distance bins; default `d_cc / 3.8 A`. |

In cluster mode `--r-nn` and `--r-nnn` are ignored: the pools come from `config_info.txt`.

### Run control

| Argument | Default | Description |
|---|---|---|
| `--no-proxy` | off | General mode only. Vacancy-only mode: write POSCARs with anions removed but no proxy substitution. Reduced-cation arguments (`--red-shell`, `--red-per-vac`, `--max-red-combos`, `--seed`) are ignored. One configuration per symmetry-unique vacancy set. |
| `--dry-run` | off | Count configurations without creating any `cfg_NNNNN/` folders or writing `summary.csv`. |
| `--force` | off | Proceed despite failed coordination checks. |
| `--out` | `configs_out` (general) or `<cfg_dir>_refined` (refinement) | Output directory. Created if it does not exist. |

## Notes

- The `config_info.txt` format is stable across both modes: files produced by general mode are directly consumable by refinement mode, and files produced by refinement mode preserve the fields the downstream pipeline expects.
- When spglib is unavailable, general mode falls back to a distance/depth fingerprint for deduplication, and refinement mode disables `--dedup-local` (it still runs with `--balanced` and the global fingerprint fallback).
- Species defaults (`Ce` / `La` / `O`) are chosen for CeO2 but all configuration output remains in the shared format regardless of species; passing `--host-cation Ti --proxy-cation Sc --anion O`, for example, will produce consistent configuration files for a Ti-based oxide with Sc as the proxy.

## Internals

### Repository layout

The codebase is organised as a small Python package `tapas/` plus a thin launcher `tapas.py` at the repository root (the interface itself lives in `tapas/cli.py`, also reachable as `python -m tapas` or, once installed, the `tapas` command).

```
TAPAS/
├── tapas.py                       # launcher: calls tapas.cli.main
├── pyproject.toml                 # pip install . (adds the `tapas` command)
├── tapas/                         # package (programmatic API)
│   ├── __init__.py                # public API re-exports
│   ├── __main__.py                # python -m tapas
│   ├── cli.py                     # subcommands enumerate / refine / cluster (+ the deprecated
│   │                              # TAPAS 1.0 flag syntax), dispatch, TapasError -> exit 1
│   ├── common.py                  # TapasError, die, warn, get_dopants, stable_hash, VALID_LAYER_KEYS
│   ├── geometry.py                # slab / nanoparticle centering, layer (slab)
│   │                              # or depth (nanoparticle) detection, radii
│   │                              # calibration, coordination check, NN/NNN
│   │                              # shell lookups, xy minimum-image distances
│   ├── symmetry.py                # spglib permutations, canonical labels,
│   │                              # distance/depth fingerprint fallback,
│   │                              # stabiliser of the vacancy set on the cation sites
│   ├── io.py                      # POSCAR writers (verified by composition
│   │                              # and coordinate round-trip),
│   │                              # config_info.txt writer and parser,
│   │                              # provenance header shared by the modes
│   ├── fixed_set.py               # input of refine/cluster: vacancy set +
│   │                              # pristine slab read from config_info.txt
│   ├── sampling.py                # --red-shell strata, quota sampling,
│   │                              # exhaustive enumeration, local-neutrality
│   │                              # filter (ArrangementSpace)
│   ├── general.py                 # run_general: enumeration mode
│   ├── vacsets.py                 # --cluster-vac: random admissible vacancy sets,
│   │                              # symmetry merge, descriptor, K-means representatives
│   ├── refine.py                  # run_refine: refinement mode
│   │                              # (--balanced, --dedup-local,
│   │                              #  --pair-samples-per-type, --min-red-dist)
│   ├── descriptor.py              # permutation-invariant descriptor (Descriptor)
│   ├── clustering.py              # cluster_arrangements: sample/enumerate,
│   │                              # PCA, K-means, coverage, funnel
│   ├── plots.py                   # clusters.png
│   └── cluster.py                 # run_cluster: front-end of the cluster mode
│                                  # (reads config_info.txt, writes the outputs)
├── requirements.txt
├── docs/                          # figures used in this README (png + svg)
├── LICENSE                        # MIT
├── legacy/                        # superseded standalone script (cluster_polarons.py),
│                                  # kept only to reproduce earlier results
├── examples/
│   ├── README.md
│   ├── make_example_poscar.py     # ASE-based builder of the demo slab
│   ├── 01_general_enumeration/
│   │   ├── README.md
│   │   ├── run.sh
│   │   └── POSCAR_CeO2_110_demo
│   └── 02_refinement/
│       ├── README.md
│       ├── run.sh
│       ├── POSCAR_CeO2_110_demo
│       └── input_cfg/             # a cfg from example 01, used as input
│           ├── POSCAR
│           └── config_info.txt
└── tests/
    ├── README.md
    ├── test_unit.py               # pytest: unit tests + golden counts of every mode
    └── test_examples.sh           # smoke tests (dry-run counts, real run, cluster mode)
```

**Module dependency graph** (`A -> B` means A imports from B):

```
tapas.py -> cli
cli --> general ----> geometry, sampling, symmetry, io
    |-> refine ------> fixed_set, symmetry, io
    '-> cluster -----> fixed_set, clustering, plots, symmetry, io
                           clustering --> sampling, descriptor
fixed_set --> geometry, io
descriptor --> geometry, symmetry
io, sampling --> symmetry
geometry, symmetry, plots --> common
```

`common`, `symmetry` and `geometry` are the leaves; `sampling` and `descriptor` hold the algorithms of the cluster mode (the strata rules of `sampling` are also used by `general`); `fixed_set` is the input shared by `refine` and `cluster`; `general`, `refine` and `cluster` are the orchestration layers; `cli` owns the argument parsing and dispatch to `run_general`, `run_refine` or `run_cluster`.

### Data and control flow

The diagram below shows the general and refinement modes side by side (cluster mode has its own diagram in its section). Both share the pre-processing stage at the top (geometry and symmetry modules) and the verified writer at the bottom; the red dashed block marks the three combinable approximate reductions that only apply in refinement mode.

<p align="center">
<img src="docs/control_flow.png" alt="Flow diagram of the general and refinement modes: a pristine POSCAR enters a shared pre-processing stage, then splits into general enumeration on the left and refinement on the right, which rejoin at a verified writer that emits one cfg folder per unique configuration plus a summary.csv" width="900">
</p>

### Programmatic use

Every utility is importable from the package root:

```python
from tapas import (
    symmetry_permutations, canonical_label, fingerprint_fallback,
    validate_and_center, classify_anion_layers, suggest_radii,
    shells_for_vacancy,
    write_config, parse_config_info,
    run_general, run_refine, run_cluster, cluster_arrangements,
)
```

Errors in the library are raised as `tapas.TapasError` (the command line prints them as `[ERROR] ...` and exits with status 1), so they can be caught from a notebook.

Use these if you want to reuse pieces of the workflow from a notebook or your own script without going through the CLI.
