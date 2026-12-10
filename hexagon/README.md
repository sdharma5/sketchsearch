# Hexagon tray: seeing how cells are arranged

Counting the cell types among the 25 nearest cells says *how many* cells of each type are near a cell, but not *where* they are. The hexagon tray adds descriptions that keep the arrangement. For every cell we lay a tray of 19 hexagon cups in three rings around it, sized by that cell's distance to its 6th nearest cell (d6), and count the cell types in each cup. The main description, **Rings with direction**, keeps the 6 cups of ring 1 apart, so the search can see which side the cells are on. Two profiles are compared with weighted Jaccard similarity, at the 6 turns of the tray. Everything uses 10 cell types, as in the rest of the project.

The code is one module of the package, `sketchsearch/hexagon.py`, and runs as the `hexagon` step of `run_all.py`. This folder holds the results quoted in the report. The method and results are also on the [documentation page](https://sketchsearch.readthedocs.io/en/latest/hexagon.html), and the [tutorial](https://sketchsearch.readthedocs.io/en/latest/notebooks/tutorials/hexagon.html) runs the arrangement test step by step.

This README covers:
1. What is where
2. The five descriptions
3. Setup
4. How to run everything, in order, and what each step should print
5. Where each number in the report comes from

---

## 1. What is where

```
sketchsearch/hexagon.py           the module
  arrangement_test()              the arrangement test (main result); options wrong=10, fast=True,
                                  all_settings=True, quick=True
  plot_arrangement_test()         the results figure
  region_test()                   region matching on the simulated tissue
  cost()                          size and exact-search speed of each description
  fast_search()                   fast search for Rings with direction (FAISS shortlist, then
                                  the exact score), at 10,000 and 100,000 neighborhoods
  check()                         every check of the test neighborhoods and the descriptions
  run()                           all of the above, as run_all.py --steps hexagon
hexagon/results/                  every result used in the report
  timings_laptop/                 the timings quoted in the report, measured on one laptop
docs/hexagon.rst                  the documentation page
docs/notebooks/tutorials/hexagon.ipynb   the tutorial
```

The module uses Yash's shared functions from `shared.py` (weighted Jaccard, `top10`, `run_queries`, `evaluate`, `region_agreement`) and the same FAISS settings as the comparison step.

## 2. The five descriptions

| Name in the report | Name in the code and result files | Numbers per profile | What it counts |
|---|---|---|---|
| Counting | `C` | 10 | each type among the 25 nearest cells |
| Shells | `S` | 20 | each type among the nearest 8 cells, and among the next 17 |
| Counting-big | `C-big h=d6` | 10 | each type over all cells in the tray (about 92), no rings |
| Rings | `R h=d6 equal` | 30 | each type in ring 0, ring 1 and ring 2 |
| Rings with direction | `D h=d6 equal` | 80 | ring 0, each of the 6 cups of ring 1, and ring 2 |

`h=d6` is the cup size and `equal` means each ring makes up one third of the profile. The other two settings that were tested are cup size `1.5d6` and `total` (every cell counts the same).

## 3. Setup

```bash
pip install -r requirements.txt
pip install faiss-cpu          # only for the fast search
```

The project folder is the one `run_all.py` uses: a folder with `data/` and `results/`. Results go to `results/synthetic/hexagon/` inside it.

- The arrangement test and the figure need **no data**: the test neighborhoods are built in memory.
- `region_test()` and `cost()` need the simulated 10K datasets made by `python run_all.py --steps tissues splits`: `data/n10000_seed0..2` and `data/n10000_seed0..2_noise10`, each with its `split.json`. `fast_search()` also uses `data/n100000_seed0..2`.

## 4. How to run everything, in order

Everything at once (parts whose data is missing are skipped):

```bash
python run_all.py --folder /path/to/project --steps hexagon
```

Or one part at a time from Python. The module reads the project folder when it is imported, so set it first:

```python
import os
os.environ['SKETCHSEARCH_FOLDER'] = '/path/to/project'
from sketchsearch import hexagon
```

Times are rough, on one CPU thread. Each part prints what it does and saves the same text in a `.txt` file. The numbers after "check" are what you should see.

**Step 1. Arrangement test (main result). No data needed.** `hexagon.arrangement_test()`
- Writes `arrangement_types10.txt` and `arrangement_types10_per_query.csv`. About 10 s.
- It builds 3 seeds × 1,800 test neighborhoods: 9 kinds (3 layouts × 5, 8 or 12 A cells) × 200, split into 120 library, 40 practice and 40 final-test neighborhoods per kind. Every non-A cell gets one of 9 other types at random.
- It scores each of the 360 final-test queries against the 1,080 library neighborhoods, by exact search.
- Check, under FINAL-TEST QUERIES: Counting 0.3309, Shells 0.7041, Counting-big 0.3333, Rings 0.6808, Rings with direction 0.7385.

**Step 2. Wrong labels. No data needed.** `hexagon.arrangement_test(wrong=10)`
- Same as step 1, but 10% of the cell labels get another type at random. Writes `arrangement_types10_wrong10.txt`. About 10 s.
- Check, FINAL-TEST: Shells 0.6729, Rings with direction 0.6560.

**Step 3. Cup size and ring weighting. No data needed.** `hexagon.arrangement_test(all_settings=True)`
- Also scores cup size 1.5 × d6 and "every cell counts the same". Writes `arrangement_types10_all.txt`. About 20 s.
- Check, PRACTICE QUERIES: Rings with direction 0.7437; Direction d6 every cell 0.6487; Direction 1.5d6 every cell 0.5842.

**Step 4. Fast search on the test neighborhoods. No data needed, needs faiss.** `hexagon.arrangement_test(fast=True)`
- Also searches Rings with direction with the fast search. Writes `arrangement_types10_fast.txt`. About 15 s.
- Check, last lines: same top 10 as exact 0.9939; same-layout share exact 0.7437, fast 0.7437.

**Step 5. Figure. Needs step 1.** `hexagon.plot_arrangement_test()`
- Writes `figures/arrangement_test_types10.png`, the bar chart in the report.

**Step 6. Region matching. Needs the 10K datasets.** `hexagon.region_test()`
- Writes `simspace_val.txt` and `.csv`. About 1–2 min.
- Check, "all val queries", clean: C 0.8767, S 0.8833, C-big h=d6 0.7953, R h=d6 equal 0.8808, D h=d6 equal 0.8792.

**Step 7. Size and speed. Needs `n10000_seed0`.** `hexagon.cost()`
- Writes `cost_val.txt` and `.csv`. About 30 s.
- Check: bytes per profile C 10, S 20, C-big 80, R 240, D 640. The times depend on the machine.

**Step 8. Fast search at 10,000 and 100,000 neighborhoods. Needs the 10K and 100K datasets and faiss.** `hexagon.fast_search()`
- Writes `fast_search.txt` and `.csv`. About 5–10 min.
- Check: share of the exact top 10 found ("recall") 0.9935, 0.9910, 0.9935 at 10K and 0.9920, 0.9885, 0.9905 at 100K; shortlist about 150 at 10K and 210 at 100K. The speed-up depends on the machine.

**Optional check.** `hexagon.check()`
- Checks the test neighborhoods of every seed (exactly k A cells among the 25 nearest and none outside, no ties, the same counts for every layout, every cell needed inside the tray) and the descriptions (Shells adds up to Counting, the ring-1 cups add up to ring 1, every profile sums to 1, a 60-degree turn leaves Rings with direction unchanged). With the 10K tissues it also works out the cell spacing again (a = 1.4723) and checks the descriptions on them. Writes `checks.txt` and ends with "All checks passed."

## 5. Where each number in the report comes from

| Report number | File in `hexagon/results/` |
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
