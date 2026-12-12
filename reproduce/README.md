# Reproducing the results

This folder is the one place to start when rerunning anything in the project: the main study (`run_all.py`), the hexagonal ring profiles, and the four tutorials. `results/` holds the saved results that are kept in the repository: those of the hexagonal ring profiles, which the report quotes. The results of the other steps are made by `run_all.py` in your project folder. The tutorials keep their results in their saved outputs, in `docs/notebooks/tutorials/`.

This README covers:
1. Setup
2. The main study, step by step
3. Hexagonal ring profiles
4. The tutorials
5. Where each number in the hexagonal ring profiles section of the report comes from
6. The settings, costs and types steps (Table 1, Section 4.1 and Section 4.2)

```
reproduce/
  README.md                         this guide
  data/                             the CODEX data for the two command-line scripts (Table 2), see data/README.md
  results/synthetic/hexagon/        saved hexagon results, laid out as run_all.py writes them
    timings_laptop/                 the hexagon timings quoted in the report, measured on one laptop
```

---

## 1. Setup

```bash
git clone https://github.com/sdharma5/sketchsearch.git
cd sketchsearch
pip install -r requirements.txt
pip install simspace            # only for the tissues step
pip install faiss-cpu hnswlib   # optional: FAISS and HNSW in the comparison and the hexagonal fast search
```

Everything runs in a *project folder* that holds `data/` and `results/`. Pass it to `run_all.py` with `--folder`, or set `SKETCHSEARCH_FOLDER`. In Google Colab, `run_all.ipynb` mounts Google Drive and runs the same command. Every setting was chosen on the validation queries (`--split val`, the default). The test split is meant to be run once, at the end, with `--split test`.

## 2. The main study

```bash
python run_all.py --folder /path/to/project                         # every step, in order
python run_all.py --folder /path/to/project --steps minhash lsh     # chosen steps only
```

Steps always run in this order. Steps that create data skip anything that already exists, so dataset folders, splits and signature files are never overwritten.

| step | module | needs | makes |
|---|---|---|---|
| `tissues` | `sketchsearch/tissues.py` | simspace | `data/n{1000,10000,100000}_seed{0,1,2}`, and `_noise{5,10,20}` copies for 1,000 and 10,000: profiles, IDs, samples, planted regions, coordinates, cell types |
| `splits` | `sketchsearch/exact.py` | `tissues` | `split.json` in every dataset folder: index, validation and test samples, and 200 query IDs each for validation and test |
| `minhash` | `sketchsearch/minhash.py` | `splits` | weighted and binary MinHash signatures (K = 32, 64, 128) in each dataset folder; `results/synthetic/minhash/`: `summary_val.csv`, `chosen_K.json`, `sketch_build_times.csv` and plots |
| `lsh` | `sketchsearch/lsh.py` | `minhash` | `results/synthetic/lsh/`: `n10000_seed0_val_tuning.csv` (the b, r tuning), one results file per dataset, `summary_val.csv` |
| `exact` | `sketchsearch/exact.py` | `splits` | `results/synthetic/exact/`: the answer key (`reference/`), `summary_val.csv`, `environment.json` |
| `team` | `sketchsearch/exact.py` | `minhash`, `lsh`, `exact` | `results/synthetic/`: `team_summary_val.csv`, `by_size_val.csv`, and plots of recall, query time, build time and memory against index size and noise |
| `comparison` | `sketchsearch/comparison.py` | `minhash` | `results/synthetic/comparison/`: `summary_val.csv`, `comparison_table_val.csv` (mean over seeds, with speed-up against exact), `recall_vs_time.png`, `methods_vs_size.png` |
| `settings` | `sketchsearch/banding.py`, `sketchsearch/settings.py` | `lsh`, `exact`, `team` | `results/synthetic/banding/` and `results/synthetic/chosen_settings.json`, see section 6 |
| `costs` | `sketchsearch/costs.py` | `settings` | `results/synthetic/final/`, see section 6 |
| `hexagon` | `sketchsearch/hexagon.py` | nothing for the arrangement test; `tissues` and `splits` for the rest | `results/synthetic/hexagon/`, see section 3 |
| `types` | `sketchsearch/gen_types.py`, `sketchsearch/types_suite.py` | `settings`, `costs` | `data/synthetic_types/` and `results/synthetic_types/`, see section 6. Runs only with `--steps types` |

**Checks.**
- On the `n1000_seed0` dataset (validation split), the package reproduces the results saved from the team's original notebooks exactly. The signatures, exact answer keys, LSH results and all weighted MinHash scan results match on every query.
- A method graded against itself gets recall 1 and loss 0, which checks the grading code.
- Timings depend on the machine.

**What you should see.** With 10 cell types and 25-cell neighborhoods:
- the weighted MinHash scan is slower than exact search, less accurate and uses more memory (a 64-value signature is larger than the 10-value profile it summarizes),
- LSH is several times faster than exact search but uses much more memory, and its settings have to be re-tuned for some dataset sizes,
- standard indexes such as the k-d tree and FAISS find nearly the exact top 10 much faster than exact search and LSH, because weighted Jaccard is a decreasing function of L1 distance when every profile sums to 1.

## 3. Hexagonal ring profiles

Hexagonal ring profiles record where the cell types lie around a cell, not only how many of each there are. Each cell is surrounded by a hexagonal grid of 19 bins in three rings, with bin size set by its distance to its 6th nearest neighbor (d6), and the cell types are counted in each bin. The method is described on the [documentation page](https://sketchsearch.readthedocs.io/en/latest/hexagon.html), and the code is `sketchsearch/hexagon.py`. Five profile types are compared; the names are those used in the report:

| profile type | code name | length | counts |
|---|---|---|---|
| Counting | `C` | 10 | each cell type among the 25 nearest neighbors (the standard profile) |
| Shells | `S` | 20 | each cell type among the 8 nearest neighbors, and among the next 17 |
| Counting-big | `C-big h=d6` | 10 | each cell type over all bins of the grid (about 92 cells), without separating the rings |
| Rings | `R h=d6 equal` | 30 | each cell type in ring 0, ring 1 and ring 2 |
| Rings with direction | `D h=d6 equal` | 80 | each cell type in ring 0, in each of the 6 bins of ring 1, and in ring 2 |

`h=d6` is the bin size, and `equal` means each ring is weighted equally. The two alternatives that were tested are bin size `1.5d6` and `total`, which weights every cell equally ("by cell" in the printed tables).

Every part at once, skipping those whose data is missing:

```bash
python run_all.py --folder /path/to/project --steps hexagon
```

Single parts from Python. The module reads the project folder when it is imported, so set it first:

```python
import os
os.environ['SKETCHSEARCH_FOLDER'] = '/path/to/project'
from sketchsearch import hexagon
```

Each part prints its results and saves the same text in a `.txt` file in `results/synthetic/hexagon/`. Times are approximate, on one CPU thread. The values after "check" should match the saved files in `reproduce/results/synthetic/hexagon/`.

**Step 1. Arrangement test. No data needed.** `hexagon.arrangement_test()`
- Builds 3 seeds × 1,800 synthetic test neighborhoods: 3 layouts (core, halves, mixed) × 5, 8 or 12 type-A cells × 200. Each seed's neighborhoods are split into an index of 1,080, 360 validation queries and 360 test queries. Every cell that is not type A has one of the 9 other cell types, chosen at random.
- Scores each query against the index by exact search and reports layout agreement: the fraction of the 10 best matches with the query's layout.
- Writes `arrangement_types10.txt` and `arrangement_types10_per_query.csv`. About 10 s.
- Check, under TEST QUERIES: Counting 0.3309, Shells 0.7041, Counting-big 0.3333, Rings 0.6808, Rings with direction 0.7385.

**Step 2. Label noise. No data needed.** `hexagon.arrangement_test(wrong=10)`
- Replaces 10% of the cell labels with another type at random. Writes `arrangement_types10_wrong10.txt`. About 10 s.
- Check, TEST QUERIES: Shells 0.6729, Rings with direction 0.6560.

**Step 3. Bin size and ring weighting. No data needed.** `hexagon.arrangement_test(all_settings=True)`
- Also scores bin size 1.5 × d6 and the weighting by cell. Writes `arrangement_types10_all.txt`. About 20 s.
- Check, VALIDATION QUERIES: Rings with direction 0.7437; Rings with direction d6 by cell 0.6487; Rings with direction 1.5d6 by cell 0.5842.

**Step 4. Fast search on the test neighborhoods. No data needed, needs faiss.** `hexagon.arrangement_test(fast=True)`
- Also runs the fast search for Rings with direction on the validation queries. Writes `arrangement_types10_fast.txt`. About 15 s.
- Check, last lines: recall (by score) 0.9939; layout agreement exact 0.7437, fast 0.7437.

**Step 5. Figure. Needs step 1.** `hexagon.plot_arrangement_test()`
- Writes `figures/arrangement_test_types10.png`, the layout-agreement figure of the report.

**Step 6. Region agreement. Needs the 10K datasets, clean and `_noise10`.** `hexagon.region_test()`
- Writes `simspace_val.txt` and `.csv`. About 1–2 min.
- Check, "all val queries", clean: C 0.8767, S 0.8833, C-big h=d6 0.7953, R h=d6 equal 0.8808, D h=d6 equal 0.8792.

**Step 7. Size and query time. Needs `n10000_seed0`.** `hexagon.cost()`
- Writes `cost_val.txt` and `.csv`. About 30 s.
- Check: bytes per profile C 10, S 20, C-big 80, R 240, D 640. Times depend on the machine.

**Step 8. Fast search at 10,000 and 100,000 neighborhoods. Needs the 10K and 100K datasets and faiss.** `hexagon.fast_search()`
- Writes `fast_search.txt` and `.csv`. About 5–10 min.
- Check: recall (by score) 0.9935, 0.9910, 0.9935 at 10K and 0.9920, 0.9885, 0.9905 at 100K; about 150 candidates per query at 10K and 210 at 100K. The speed-up depends on the machine.

**Optional check.** `hexagon.check()`
- Checks the test neighborhoods of every seed: exactly k type-A cells among the 25 nearest neighbors and none outside them, no ties, the same composition for every layout, and every cell needed inside the grid.
- Checks the profile types: Shells adds up to Counting, the ring-1 bins add up to ring 1, every profile sums to 1, and a 60-degree rotation leaves Rings with direction unchanged.
- With the 10K tissues, it also recomputes the cell spacing of the test neighborhoods (a = 1.4723) and checks the profile types on the tissues.
- Writes `checks.txt`, which ends with "All checks passed."

## 4. The tutorials

The tutorials are notebooks in `docs/notebooks/tutorials/`, saved with their outputs so that the documentation site shows them without running anything. To rerun one, open it in Jupyter from that folder after `pip install -e ".[tutorials]"` (pandas, matplotlib). The CODEX tutorials download their data from pinned commits of the repositories named below each time they run, so they need internet. Timings depend on the machine; every other number should match.

| tutorial | data | what it should show |
|---|---|---|
| `quickstart.ipynb` | `data/example_cells.csv` (in the repository): `n10000_seed0`, 14 simulated tissues of 1,000 cells, 10 cell types | 1,000 queries from `tissue2` against 13,000 cells; overall region agreement 0.854 |
| `mouse_spleen.ipynb` | Goltsev et al. (2018), three BALB/c spleens, via CytoCommunity (about 1.4 MB); 245,280 cells, 27 cell types | 1,000 queries from BALBc-1; compartment agreement 0.751. Method table: k-d tree recall 0.998, LSH 0.973, k-means 0.994, each with agreement 0.749 to 0.751 |
| `colorectal_cancer.ipynb` | Schürch et al. (2020), via TissueSchematics (about 67 MB); 247,089 cells, 28 cell types, 127 spots, 35 patients | 1,000 queries from patient 1 against the cohort; CN agreement 0.699. Method table: k-d tree recall 0.998, LSH 0.939 |
| `hexagon.ipynb` | none: the test neighborhoods are built in memory | steps 1 and 2 of section 3: layout agreement 0.739 for Rings with direction against 0.331 for Counting; 0.656 against 0.673 for Shells with 10% wrong labels |

The CODEX tutorials shuffle the rows before assigning cell IDs, with a fixed seed, so that tied matches do not depend on the order of the published files. Rerunning them gives the same matches.

The two CODEX tutorials are also plain scripts for the command line. From the top folder of the repository, `python reproduce/codex_mouse_spleen.py` and `python reproduce/codex_colorectal_cancer.py` print the same results (Table 2 of the report). They need no internet: they read copies of the two CODEX datasets shipped in `reproduce/data/` (2.8 MB in all; sources, papers and what was trimmed are in `reproduce/data/README.md`). The colorectal copy keeps only the 7 columns the script uses. If a copy is missing, the script downloads the original from the pinned commit into `codex_data/` and reuses that download on later runs.

## 5. Where each number in the hexagonal ring profiles section of the report comes from

Some result files (`simspace_val.*` and `timings_laptop/`, made with the original hexagon scripts) use older terms: *practice* queries for the validation queries, *description* for profile type, *cup sizes* for bin sizes, *turn* for rotation, *region matching* for region agreement, *groups* for FAISS clusters and *shortlist* for the candidates.

| number in the report | file in `results/synthetic/hexagon/` |
|---|---|
| Layout agreement: 0.739 (Rings with direction), 0.704 (Shells), 0.681 (Rings), 0.333 (Counting-big), 0.331 (Counting), and by layout | `arrangement_types10.txt` |
| 10% wrong labels (0.656 against 0.673 for Shells) | `arrangement_types10_wrong10.txt` |
| Bin size and ring weighting (0.744 against 0.649, and as low as 0.584 with larger bins) | `arrangement_types10_all.txt` (validation queries) |
| Fast search on the test neighborhoods (99.4%, layout agreement unchanged at 0.744) | `arrangement_types10_fast.txt` |
| Region agreement (Counting 0.877, Rings with direction 0.879) | `simspace_val.txt` |
| Size and exact query time (640 against 10 bytes; 16.1 against 1.2 ms) | `timings_laptop/cost_val.csv` |
| Fast search at 100,000 (99.0% of the exact top 10, on average 119 times faster) | `timings_laptop/fast_search.csv` (setting 2) |
| The figure | `figures/arrangement_test_types10.png` |

The `arrangement_*` files and the figure were made with `sketchsearch/hexagon.py`. `simspace_val.*` and `timings_laptop/` were made with the original hexagon scripts, which the module replaces and reproduces exactly (the same values for every query), so they still use the older terms. Running `cost()` and `fast_search()` again gives the same sizes, recall and agreement, but the times depend on the machine.

## 6. The settings, costs and types steps (Table 1, Section 4.1 and Section 4.2)

These three steps (Shaker) run the comparisons behind Table 1, Section 4.1 and Section 4.2 of the report:

- the LSH setting for each dataset size (K = 32, 8 x 4 for 1,000 neighborhoods; K = 64, 8 x 8 for 10,000; K = 128, 8 x 16 for 100,000);
- every method on the 27 datasets of the main study, with the same cost measurements for every method (time, index size and memory);
- region agreement of each method, by region and by cell type;
- 12 more datasets with 50 and 200 cell types (10,000 and 100,000 neighborhoods, 3 seeds each), and every method on them. With the 27 datasets of the main study, these are the 39 datasets of the report.

They need `pip install faiss-cpu psutil` as well as `requirements.txt`.

```bash
python run_all.py --folder /path/to/project                                               # includes settings and costs (validation)
python run_all.py --folder /path/to/project --split test --steps minhash lsh exact team comparison costs
python run_all.py --folder /path/to/project --steps types                                 # 50 and 200 cell types, validation; hours
python run_all.py --folder /path/to/project --split test --steps types                    # their test split
```

Each module can also be run on its own, from the top folder of the repository (set the project folder with `SKETCHSEARCH_FOLDER`):

| module | command | what it does | time* |
|---|---|---|---|
| `banding.py` | `python -m sketchsearch.banding` | tries 9 LSH settings on the 9 clean datasets (validation) and picks one per size | 1 min |
| `settings.py` | `python -m sketchsearch.settings` | collects the chosen settings into `results/synthetic/chosen_settings.json` | seconds |
| `costs.py` | `python -m sketchsearch.costs --split val` (or `test`) | every method on the 27 datasets: recall, query time, build time, index size and memory, in `results/synthetic/final/` | 3 min |
| `test_report.py` | `python -m sketchsearch.test_report` | prints the test results by size, next to the validation results | seconds |
| `region_by_group.py` | `python -m sketchsearch.region_by_group` | region agreement of each method, by region and by cell type (both splits) | 2 min |
| `gen_types.py` | `python -m sketchsearch.gen_types --types 50 200 --seeds 0 1 2 --size 10000` (then `--size 100000`) | makes the datasets with 50 and 200 cell types (SimSpace), in `data/synthetic_types/` | 10 min, then about 2.5 hours |
| `types_lean_check.py` | `python -m sketchsearch.types_lean_check` | checks that the low-memory loading gives exactly the same answers; `types_suite.py` does not start without it | 2 min |
| `types_suite.py` | `python -m sketchsearch.types_suite --split val --group 10K` (then `T10_100K`, `T50_100K`, `T200_100K`, then `--combine`; and `--split test`) | every method on the datasets with 10, 50 and 200 cell types, in `results/synthetic_types/final/` | 6 min for `10K`, 3 min for `T10_100K`, hours for the others |

\* Measured on a 2-core machine. Times depend on the machine. The peak memory of `costs.py` is about 2.2 GB.

`python -m sketchsearch.gen_types --prove-t10` is an extra check: it makes the 10,000-neighborhood dataset with 10 cell types (seed 0) again with the same code, and checks that it matches `data/n10000_seed0` byte for byte.

`shared_any.py` and `minhash_any.py` hold only the parts of the team's shared functions and MinHash code that change for any number of cell types; everything else, and the LSH, k-d tree and FAISS code, is imported from `shared.py`, `minhash.py`, `lsh.py`, `comparison.py` and `hexagon.py` unchanged. `sparse_exact.py` is an exact search for many cell types, `lean_load.py` reads a large dataset a block at a time, and `save_output.py` copies what a module prints into a text file.

**What you should see.**
- `banding.py`: the K=64, b=8, r=8 rows match the LSH step's results, and the chosen settings are K=32,b=8,r=4 (1,000), K=64,b=8,r=8 (10,000) and K=128,b=8,r=16 (100,000).
- `settings.py` and `costs.py`: "Self-check passed" lines. `costs.py` checks that its rows for the team settings match the saved summaries of the minhash, lsh and exact steps within 1e-9.
- `test_report.py`: "Consistency check with the team test run: PASS".
- `region_by_group.py`: it recomputes every run and stops if a recall differs from `summary_<split>.csv`.

**Where the report's numbers are.**

| report | file | columns |
|---|---|---|
| Table 1, recall and query time | `results/synthetic/final/summary_test.csv`, rows with 100,000 neighborhoods, mean of 3 seeds | `recall_score_mean`, `query_ms_median` |
| Table 1, memory (the operating system's) | `results/synthetic_types/final/costs_val.csv`, rows `n100000_seed0` to `n100000_seed2` (made by `types_suite.py`, group `T10_100K`), mean of 3 seeds | `os_resident_bytes` |
| Section 4.1, the 1,000-neighborhood LSH setting (recall 0.977) | `results/synthetic/final/summary_test.csv`, `n1000_seed*`, `lsh_rerank K=32,b=8,r=4` | `recall_score_mean` |
| Section 4.1, noise | `results/synthetic/final/summary_test.csv`, `n10000_seed*_noise*` | `recall_score_mean` |
| Section 4.2 | `results/synthetic_types/final/summary_test.csv` | `recall_score_mean`, by number of cell types |
| Memory measured inside Python, for comparison | `results/synthetic/final/costs_test.csv` | `index_bytes`, `measured_resident_total_bytes` |

**Memory depends on the operating system.** The memory in Table 1 is the operating system's private memory of a fresh process for each method, measured on one Windows laptop (the `os_counter` column says which counter was used). On Linux the same code reads a different counter (resident memory, which also counts shared libraries), so the numbers are higher: for example about 44 MB for exact search instead of 6.4 MB, and 447 and 582 MB for the two LSH settings instead of 300 and 477 MB. The comparison does not change: LSH needs far more memory than exact search. The memory measured inside Python (`measured_resident_total_bytes`) is the same on every machine.

**Library versions.** The sketch methods and exact search give the same numbers on any machine. FAISS and the k-d tree can differ slightly between library versions (up to 0.005 in recall). To get exactly the saved numbers, use `pip install faiss-cpu==1.16.0 scikit-learn==1.9.1`.
