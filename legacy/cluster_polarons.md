> **Legacy.** This standalone script is superseded by the cluster mode of TAPAS (`tapas POSCAR --refine CFG_DIR --cluster K`, see the main README), which adds symmetry handling, exact enumeration when the space is small and nanoparticle/dopant support. It is kept here only to reproduce earlier results.

# cluster_polarons.py: selection of representative Ce3+ arrangements

## Purpose

Given a slab with a fixed set of oxygen vacancies, the number of ways to place the 2·nVO Ce3+ among the N Ce atoms is C(N, 2·nVO). For the Ce44O88 slab with 8 vacancies and 16 Ce3+ this is C(44,16) = 4.17·10^11 (Ce3+ are indistinguishable, so the count is of sets, not of ordered assignments). It cannot be run with mMACE, let alone DFT+U. The script reduces this space to a small set of representative arrangements (default 200), each with a weight (the fraction of the sampled space it stands for).

Ce3+ positions are fixed during the mMACE optimisation (frozen moments, tag 1 on the Ce3+), so a distorted starting geometry is not a problem: the arrangement is the variable, not the geometry.

## Input

A VASP file (e.g. `CONTCAR_visualizar`) with four species:

| Species | Meaning |
|---|---|
| Ce | Ce4+ |
| Ra | Ce3+ of a reference pattern (must be exactly 2·nVO atoms) |
| O | lattice oxygen |
| F | marks the vacancy sites (positions of the removed O) |

A leading line starting with `cat` is skipped automatically. Ra and Ce are treated as the same pool of N cation sites; Ra only defines the reference pattern that is compared with the representatives at the end.

## Algorithm

### 0. Geometry and shells

- Ce-vacancy distances (Dcv) and Ce-Ce distances (Dcc) are computed with the minimum-image convention in x and y (periodic) and not in z.
- Each Ce is classified per vacancy: first shell NN (d ≤ `--r_nn`, default 3.0 Å, since the relaxed Ce sit about 2.6 Å from the ideal O site), second shell NNN (`--r_nn` < d ≤ `--r_nnn`, default 5.0 Å).
- Two pools: Ce that are NN of at least one vacancy (30 in this slab), and Ce that are only NNN (14).
- Ce layers are obtained from z (gap > 1.5 Å starts a new layer).

### 1. Stratified sampling

Uniform sampling over all C(N,K) sets would be dominated by the strata with many second-shell Ce3+, because those combinations are far more numerous. As TAPAS does, sampling is stratified by the number k of Ce3+ taken from the first-shell pool (k = 2..16 here, 15 strata), with the same number of draws per stratum. For each stratum: k Ce from the NN pool and K−k from the NNN-only pool, chosen at random; duplicates are removed (sets are sorted).

Local-neutrality filter (on by default, disable with `--no_local`): each vacancy releases 2 electrons, so every vacancy must be able to give its 2 electrons to Ce of its own NN+NNN shells, without sharing. This is a bipartite matching problem (Ce3+ vs 2 slots per vacancy, solved with `maximum_bipartite_matching`); a set is kept only if all K Ce3+ can be assigned. About 80 % of the sets survive. The strata are oversampled by 1.4 to compensate for this loss, and the final list is a random truncation to `--nsamples`.

The sample is not uniform in the whole space (uniform per stratum, locally neutral), and it covers 100,000 sets, that is 2.4·10^-7 of C(44,16). What matters is the coverage in descriptor space (step 4), not the fraction of the space.

### 2. Permutation-invariant descriptor

Every set is described by 37 features, grouped in five blocks:

1. Ce3+ per Ce layer (4 features).
2. Per vacancy, number of Ce3+ in its NN shell and in its NNN shell (2·nVO = 16).
3. Histogram of Ce3+-vacancy distances (7 bins: 3.5, 5, 6.5, 8, 10, 13 Å).
4. Histogram of Ce3+-Ce3+ distances (8 bins: 3.5, 4.5, 5.5, 6.5, 7.5, 9, 11, 14 Å).
5. Coulomb proxy E = Σ 1/r(e-e) − 2 Σ 1/r(e-v), with Ce3+ as charge −1 and the vacancy as +2 (a cheap electrostatic score), and the number of adjacent Ce3+ (first bin of block 4).

The descriptor does not depend on how Ce3+ are labelled. Features are standardised, each block is multiplied by 1/√(block size) so that all blocks weigh the same, and a PCA keeps 97 % of the variance (19 components).

### 3. Clustering and representatives

- K-means with `--k` clusters (default 200) in PCA space.
- The representative of a cluster is the sample closest to its centroid; the weight is the cluster size over the number of samples.
- As a diagnostic, for k/4, k/2, k and 2k the script prints the fraction of the variance of the Coulomb proxy explained by the clusters (0.885 at k = 200).

### 4. Coverage and reference check

- In-sample: distance to the nearest representative of 5000 sets used for the clustering.
- Hold-out (`--holdout`, default 20000): the sampling is repeated with another seed (seed + 1), the sets already used are removed, and the remaining new independent sets are projected with the same standardisation and PCA. If their distance to the nearest representative has the same distribution as the in-sample one, the representatives are not overfitted and more samples would not change the picture. For slabX: median 1.30 vs 1.31, 90th percentile 1.61 vs 1.63, maximum 2.72.
- The Ra pattern is projected too: distance to the nearest representative, percentile among the random samples, its cluster (size, weight) and its Coulomb proxy against that of the cluster representative.

What this does not guarantee: that the energy (mMACE or DFT) is homogeneous inside a cluster, and that the low-energy tail (rare under uniform sampling) is densely represented. Both should be checked after the mMACE runs, with the extra members in `_samples.npz`.

## Usage

```
python cluster_polarons.py --poscar CONTCAR_visualizar --nsamples 100000 --k 200 --holdout 20000 --out slabX
```

| Argument | Default | Meaning |
|---|---|---|
| `--poscar` | required | input VASP file (Ce, Ra, O, F) |
| `--nsamples` | 100000 | sets sampled |
| `--k` | 200 | number of representatives |
| `--r_nn` | 3.0 | first-shell cutoff (Å) |
| `--r_nnn` | 5.0 | second-shell cutoff (Å) |
| `--no_local` | off | disable the 2-Ce3+-per-vacancy filter |
| `--holdout` | 20000 | fresh sets for the coverage test |
| `--seed` | 42 | random seed |
| `--out` | clusters | output prefix |

Needs numpy, scipy, scikit-learn, ase and matplotlib. Runtime is about 80 s for 100,000 sets.

## Outputs

| File | Content |
|---|---|
| `<out>_reps.csv` | rep, cluster_size, weight_%, n_first_shell, n_second_shell_only, per_layer, coulomb_proxy, Ce3+ atom numbers (1-based, as in the input file) |
| `<out>_reps.xyz` | extxyz with the K representatives, Ce3+ = tag 1, F removed, Ra renamed Ce; the frame index is `rep` |
| `<out>_samples.npz` | `samples` (sets, as indices in the Ce list), `labels` (cluster of each set), `reps`, `ce_index` |
| `<out>_clusters.png` | PC1 vs PC2 coloured by first-shell count with representatives and reference; histogram of the Coulomb proxy (all vs representatives); histogram of cluster sizes |

## Workflow after the clustering

1. `make_xyz_sets.py` builds one mMACE job per representative (see the header of the script).
2. After the runs: `rank_catalogue.py --sets cat_8vac_slabx --out ranking_slabx --sp_dir sp_slabx` ranks them and selects the single points (top 10 and each 10 % of the ranking).
3. DFT+U single points on those; weights from `_reps.csv` give the population of each cluster.
4. To test the within-cluster energy spread, take extra members of some clusters from `_samples.npz` (`labels == c`) and run them with mMACE.
