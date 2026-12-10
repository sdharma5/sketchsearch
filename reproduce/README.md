# Reproducing the results

This folder is the one place to start when rerunning anything in the project: the main study (`run_all.py`), the hexagon tray, and the five tutorials. `results/` holds the saved results that are kept in the repository: those of the hexagon tray, which the report quotes. The results of the other steps are made by `run_all.py` in your project folder. The tutorials keep their results in their saved outputs, in `docs/notebooks/tutorials/`.

This README covers:
1. Setup
2. The main study, step by step
3. The hexagon tray
4. The tutorials
5. Where each number in the hexagon part of the report comes from

```
reproduce/
  README.md                         this guide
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
pip install faiss-cpu hnswlib   # optional: FAISS and HNSW in the comparison, the hexagon fast search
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
| `hexagon` | `sketchsearch/hexagon.py` | nothing for the arrangement test; `tissues` and `splits` for the rest | `results/synthetic/hexagon/`, see section 3 |

**Checks.**
- On the `n1000_seed0` dataset (validation split), the package reproduces the results saved from the team's original notebooks exactly. The signatures, exact answer keys, LSH results and all signature-scan results match on every query.
- A method graded against itself gets recall 1 and loss 0, which checks the grading code.
- Timings depend on the machine.

**What you should see.** With 10 cell types and 25-cell neighborhoods:
- exact search is already fast,
- the weighted MinHash signature scan is slower than exact search and less accurate (a 64-value signature is larger than the profile it summarizes),
- LSH is several times faster than exact search but uses more memory,
- standard indexes such as the k-d tree return exact answers several times faster than exact search, because weighted Jaccard is a decreasing function of L1 distance when every profile sums to 1.

## 3. The hexagon tray

The hexagon tray describes a neighborhood by where its cell types are, not only by how many there are. For every cell, a tray of 19 hexagon cups in three rings is laid around it, sized by the cell's distance to its 6th nearest cell (d6), and the cell types are counted in each cup. The method is on the [documentation page](https://sketchsearch.readthedocs.io/en/latest/hexagon.html), and the code is `sketchsearch/hexagon.py`.

| Name in the report | Name in the code and result files | Numbers per profile | What it counts |
|---|---|---|---|
| Counting | `C` | 10 | each type among the 25 nearest cells |
| Shells | `S` | 20 | each type among the nearest 8 cells, and among the next 17 |
| Counting-big | `C-big h=d6` | 10 | each type over all cells in the tray (about 92), no rings |
| Rings | `R h=d6 equal` | 30 | each type in ring 0, ring 1 and ring 2 |
| Rings with direction | `D h=d6 equal` | 80 | ring 0, each of the 6 cups of ring 1, and ring 2 |

`h=d6` is the cup size and `equal` means each ring makes up one third of the profile. The other two settings that were tested are cup size `1.5d6` and `total` (every cell counts the same).

Everything at once, skipping the parts whose data is missing:

```bash
python run_all.py --folder /path/to/project --steps hexagon
```

Or one part at a time. The module reads the project folder when it is imported, so set it first:

```python
import os
os.environ['SKETCHSEARCH_FOLDER'] = '/path/to/project'
from sketchsearch import hexagon
```

Times are rough, on one CPU thread. Each part prints what it does and saves the same text in a `.txt` file. The numbers after "check" are what you should see, and match the files in `results/synthetic/hexagon/`.

**Step 1. Arrangement test (main result). No data needed.** `hexagon.arrangement_test()`
- Writes `arrangement_types10.txt` and `arrangement_types10_per_query.csv`. About 10 s.
- Builds 3 seeds × 1,800 test neighborhoods: 9 kinds (3 layouts × 5, 8 or 12 A cells) × 200, split into 120 library, 40 practice and 40 final-test neighborhoods per kind. Every non-A cell gets one of 9 other types at random. Each of the 360 final-test queries is scored against the 1,080 library neighborhoods, by exact search.
- Check, under FINAL-TEST QUERIES: Counting 0.3309, Shells 0.7041, Counting-big 0.3333, Rings 0.6808, Rings with direction 0.7385.

**Step 2. Wrong labels. No data needed.** `hexagon.arrangement_test(wrong=10)`
- 10% of the cell labels get another type at random. Writes `arrangement_types10_wrong10.txt`. About 10 s.
- Check, FINAL-TEST: Shells 0.6729, Rings with direction 0.6560.

**Step 3. Cup size and ring weighting. No data needed.** `hexagon.arrangement_test(all_settings=True)`
- Also scores cup size 1.5 × d6 and "every cell counts the same". Writes `arrangement_types10_all.txt`. About 20 s.
- Check, PRACTICE QUERIES: Rings with direction 0.7437; Direction d6 every cell 0.6487; Direction 1.5d6 every cell 0.5842.

**Step 4. Fast search on the test neighborhoods. No data needed, needs faiss.** `hexagon.arrangement_test(fast=True)`
- Writes `arrangement_types10_fast.txt`. About 15 s.
- Check, last lines: same top 10 as exact 0.9939; same-layout share exact 0.7437, fast 0.7437.

**Step 5. Figure. Needs step 1.** `hexagon.plot_arrangement_test()`
- Writes `figures/arrangement_test_types10.png`, the bar chart in the report.

**Step 6. Region matching. Needs the 10K datasets, clean and `_noise10`.** `hexagon.region_test()`
- Writes `simspace_val.txt` and `.csv`. About 1–2 min.
- Check, "all val queries", clean: C 0.8767, S 0.8833, C-big h=d6 0.7953, R h=d6 equal 0.8808, D h=d6 equal 0.8792.

**Step 7. Size and speed. Needs `n10000_seed0`.** `hexagon.cost()`
- Writes `cost_val.txt` and `.csv`. About 30 s.
- Check: bytes per profile C 10, S 20, C-big 80, R 240, D 640. The times depend on the machine.

**Step 8. Fast search at 10,000 and 100,000 neighborhoods. Needs the 10K and 100K datasets and faiss.** `hexagon.fast_search()`
- Writes `fast_search.txt` and `.csv`. About 5–10 min.
- Check: share of the exact top 10 found ("recall") 0.9935, 0.9910, 0.9935 at 10K and 0.9920, 0.9885, 0.9905 at 100K; shortlist about 150 at 10K and 210 at 100K. The speed-up depends on the machine.

**Optional check.** `hexagon.check()`
- Checks the test neighborhoods of every seed (exactly k A cells among the 25 nearest and none outside, no ties, the same counts for every layout, every cell needed inside the tray) and the descriptions (Shells adds up to Counting, the ring-1 cups add up to ring 1, every profile sums to 1, a 60-degree turn leaves Rings with direction unchanged).
- With the 10K tissues, it also works out the cell spacing again (a = 1.4723) and checks the descriptions on them.
- Writes `checks.txt` and ends with "All checks passed."

## 4. The tutorials

The tutorials are notebooks in `docs/notebooks/tutorials/`, saved with their outputs so that the documentation site shows them without running anything. To rerun one, open it in Jupyter from that folder after `pip install -e ".[tutorials]"` (pandas, matplotlib, anndata). The CODEX tutorials download their data the first time they run, from pinned commits of the repositories named below, into `codex_data/`. Timings depend on the machine; every other number should match.

| tutorial | data | what it should show |
|---|---|---|
| `quickstart.ipynb` | `data/example_cells.csv` (in the repository): `n10000_seed0`, 14 simulated tissues of 1,000 cells, 10 cell types | 1,000 queries from `tissue2` against 13,000 cells; overall region agreement 0.854 |
| `mouse_spleen.ipynb` | Goltsev et al. (2018), three BALB/c spleens, via CytoCommunity (about 1.4 MB); 245,280 cells, 27 cell types | 1,000 queries from BALBc-1; compartment agreement 0.751. Method table: k-d tree recall 0.998, LSH 0.973, k-means 0.994, each with agreement 0.749 to 0.751 |
| `colorectal_cancer.ipynb` | Schürch et al. (2020), via TissueSchematics (about 67 MB); 247,089 cells, 28 cell types, 127 spots, 35 patients | 1,000 queries from patient 1 against the cohort; CN agreement 0.699. Method table: k-d tree recall 0.998, LSH 0.939 |
| `human_tonsil.ipynb` | Tan et al. (2025), SPACEc example (about 2.5 MB); 2,000 cells, 13 cell types | 1,000 queries from the healthy tonsil against tonsillitis; agreement 0.931; agreement by number of neighbors (5 to 50) |
| `hexagon.ipynb` | none: the test neighborhoods are built in memory | the arrangement test of section 3, steps 1 and 2: same-layout share 0.739 for Rings with direction against 0.331 for Counting; 0.656 against 0.673 for Shells with 10% wrong labels |

The CODEX tutorials shuffle the rows before assigning cell IDs, with a fixed seed, so that tied matches do not depend on the order of the published files. Rerunning them gives the same matches.

## 5. Where each number in the hexagon part of the report comes from

| Report number | File in `results/synthetic/hexagon/` |
|---|---|
| Same-layout share: 0.739 (Rings with direction), 0.704 (Shells), 0.681 (Rings), 0.333 (Counting-big), 0.331 (Counting), and by layout | `arrangement_types10.txt` |
| 10% wrong labels (0.656 vs 0.673 for Shells) | `arrangement_types10_wrong10.txt` |
| Cup size and ring weighting (0.744 vs 0.649, and as low as 0.584 with bigger cups) | `arrangement_types10_all.txt` (practice queries) |
| Fast search on the test neighborhoods (99.4%, same-layout share unchanged at 0.744) | `arrangement_types10_fast.txt` |
| Region matching (Counting 0.877, Rings with direction 0.879) | `simspace_val.txt` |
| Size and exact query time (640 vs 10 bytes; 16.1 vs 1.2 ms) | `timings_laptop/cost_val.csv` |
| Fast search at 100,000 (99.0% of the exact top 10, on average 119 times faster) | `timings_laptop/fast_search.csv` (setting 2) |
| The figure | `figures/arrangement_test_types10.png` |

The `arrangement_*` files and the figure were made with `sketchsearch/hexagon.py`. `simspace_val.*` and `timings_laptop/` were made with the original hexagon scripts, which the module replaces and reproduces exactly (same per-query results). Running `cost()` and `fast_search()` again gives the same sizes, shares and scores, but the times depend on the machine.
