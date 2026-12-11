# Tests

Two layers. `test_examples.sh` is an end-to-end smoke test (no pytest, no
network, no external data, under 30 seconds, leaves nothing on disk).
`test_unit.py` is a pytest suite with unit tests and the golden counts of every
mode and flag combination on the demo slab.

## Run

```bash
bash tests/test_examples.sh
pip install pytest      # scikit-learn for the cluster tests
pytest tests/
```

Both exit non-zero on any failure.

## What is covered

| # | Test | Checks |
|---|---|---|
| T1 | package import | `tapas` imports and exposes `run_general`, `run_refine`, `canonical_label`, `symmetry_permutations`, `write_config`, `parse_config_info`, `validate_and_center`, `shells_for_vacancy`, and a non-empty `__version__` |
| T2 | CLI help | `python tapas.py --help` exits 0 |
| T3 | example 01 dry-run | general mode on the demo slab yields 190 unique configurations (deterministic with `--seed 42`) |
| T4 | example 02 dry-run | refinement with `--balanced --dedup-local` on the shipped `input_cfg/` yields 160 unique configurations |
| T5 | real end-to-end run | repeats example 01 without `--dry-run` and verifies that 190 `cfg_NNNNN/` folders are written, each with a `POSCAR` and a `config_info.txt`, plus a top-level `summary.csv` |
| T6 | config_info.txt format | the written `config_info.txt` is in English (no leftover Spanish strings) and round-trips through `parse_config_info` |
| T7 | cluster mode, sampling | 6 representatives, 4 La and 22 O each, sample fractions add to 100, `representatives.xyz` and `samples.npz` written (needs scikit-learn) |
| T8 | cluster mode, exhaustive | all 360 admissible sets enumerated, exact fractions add to 100, funnel in `summary.csv` (needs scikit-learn) |

All counts are deterministic.

## pytest suite (`test_unit.py`)

| Area | Checks |
|---|---|
| package | version of `pyproject.toml` equals `tapas.__version__`; `die` raises `TapasError`; the CLI reports it with status 1 |
| command line | the subcommands `enumerate`, `refine`, `cluster` give exactly the same arguments as the deprecated TAPAS 1.0 syntax (mode chosen by flags), which still runs and prints a deprecation notice on stderr; flags of another mode are rejected; golden counts of every mode use the subcommands |
| symmetry | vectorised `symmetry_permutations` equal to the per-atom reference; `canonical_label` equal to the loop version and invariant under every symmetry operation; `canonical_sets`, stabiliser of the vacancy set |
| sampling | Hall filter equal to the per-set bipartite matching (4 to 8 vacancies, both outcomes present); `--red-shell` strata rules; quota `waterfill`; bitmask set keys equal to tuple sets |
| cluster | descriptor invariant under the order of the cations; exhaustive mode enumerates exactly the admissible sets; `--no-r2-diagnostic` does not change the result |
| general mode | golden counts: example 01, `both_faces`, `same_face`, `--nvac 1`, `--no-proxy`, the four `--red-shell` variants, three vacancies, and the fallback without spglib |
| refinement | golden counts: `--balanced`, `--dedup-local`, both, plain, `--pair-samples-per-type 1` |
| outputs | cluster exhaustive (weights add to 360) and sampling runs; summary.csv and config_info.txt end with a newline |

The golden counts were obtained with the code before the refactoring, with the same seeds.

