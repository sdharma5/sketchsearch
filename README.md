# Sketch-Based Near-Neighbor Indexing of Cellular Neighborhoods in Spatial Omics Data

`sketchsearch` is a Python package and command-line tool for finding cells with similar *cellular neighborhoods* in spatial omics data. Each cell is described by a *neighborhood profile*, the cell-type composition of its nearest spatial neighbors. Given a query cell, `sketchsearch` returns the cells whose profiles are most similar under weighted Jaccard similarity, a task we call a *neighborhood query*. Search can be done exactly, with sketch-based indexes (weighted MinHash and locality-sensitive hashing), or with standard nearest-neighbor indexes (k-d tree, k-means, HNSW, FAISS).

![Overview of sketchsearch](docs/_static/overview.png)

`sketchsearch` can be used for:

- **Querying a neighborhood of interest.** Find every location, in one tissue sample or across many, whose cellular composition resembles a chosen neighborhood.
- **Benchmarking neighborhood search methods.** Compare exact search, weighted MinHash scans, LSH and standard indexes on the same queries, with the same grading and cost reporting.
- **Reproducing our experiments.** Rerun the full study on simulated tissues with planted regions, controlled label noise and index sizes from 1,000 to 100,000 neighborhoods.

## Method overview

**Neighborhood profiles.** For a cell $i$ with $k$ nearest neighbors in the same sample (default $k = 25$), the profile $p_i$ is a vector with one entry per cell type, where $p_i[t]$ is the fraction of those neighbors that are of type $t$. Every profile sums to 1.

**Similarity.** Two neighborhoods are compared with weighted Jaccard similarity,

$$J(p, q) = \frac{\sum_t \min(p_t, q_t)}{\sum_t \max(p_t, q_t)},$$

which is 1 for identical compositions and 0 for neighborhoods that share no cell types.

**Search methods.**

| method | description |
|---|---|
| `exact` | Scores the query against every neighborhood in the index. This is the reference answer for all other methods. |
| `wmh_scan` | Computes a weighted MinHash signature of length $K$ for every profile (Ioffe, 2010) and ranks neighborhoods by the fraction of matching signature positions. |
| `binary_minhash` | Same as `wmh_scan`, but on the set of cell types present, ignoring their proportions. |
| `lsh` | Splits each weighted MinHash signature into $b$ bands of $r$ values. Only neighborhoods that share at least one band with the query are scored exactly. |
| `kdtree`, `faiss`, `hnsw` | Retrieves the 50 closest profiles with a standard index, then scores those exactly. |
| `kmeans` | Groups the profiles into 9 clusters, following Schürch et al. (2020), and scores every neighborhood in the query's cluster. |

For a pair of neighborhoods with similarity $s$, the probability that LSH considers the pair is $1 - (1 - s^r)^b$. The choice of $b$ and $r$ sets how many candidates are scored and how many true matches are missed.

**Weighted Jaccard and L1 distance.** Because every profile sums to 1, weighted Jaccard can be written in terms of the L1 distance $d = \lVert p - q \rVert_1$:

$$J(p, q) = \frac{2 - d}{2 + d}.$$

Weighted Jaccard is therefore a decreasing function of L1 distance, and the top neighbors under one are exactly the top neighbors under the other. This is why standard nearest-neighbor indexes such as the k-d tree and FAISS, which retrieve the closest profiles and then score them exactly, answer the query almost exactly.

## Main findings

With 10 cell types, 25-cell neighborhoods and 100,000 neighborhoods in the index (test queries; memory as measured by the operating system):

- The weighted MinHash scan is slower than exact search (23.5 against 15.0 ms per query) and uses 8 times the memory (53.4 against 6.4 MB), because a 64-value signature is larger than the 10-value profile it summarizes.
- LSH is 7 to 47 times faster than exact search, but it needs 300 to 477 MB of memory against 6.4 MB for exact search, and its settings had to be re-tuned for some dataset sizes.
- Standard indexes find the exact top 10 in 0.07 ms (FAISS) and 0.24 ms (k-d tree), against 15.0 ms for exact search, as expected from the L1 equivalence above.
- With 50 and 200 cell types, the sketches lose the most accuracy: no weighted MinHash scan reaches 0.90 recall, and LSH reaches at most 0.82 with 200 cell types.
- Binary MinHash, which only records which cell types are present, was tested but not used further. HNSW is included in the package but was not part of the final experiments.

On published CODEX data (the tutorials on the documentation site), with 27 to 28 cell types and 160,000 to 240,000 neighborhoods per index:

- Exact search takes 20 to 30 ms per query.
- The k-d tree returns nearly the same top 10 (recall 0.998) 10 to 30 times faster, and LSH and k-means are several times faster with recall between 0.94 and 0.99.
- Matches agree with the published tissue annotations far above chance: 75% of matches lie in the same splenic compartment as the query (mouse spleen), and 70% carry the same cellular neighborhood (colorectal cancer, searched across patients).

## Installation

`sketchsearch` requires Python 3.9 or newer, along with `numpy`, `scipy` and `scikit-learn`, which are installed automatically.

```bash
pip install git+https://github.com/sdharma5/sketchsearch.git
```

Optional packages: `faiss-cpu` and `hnswlib` for the FAISS and HNSW methods, `simspace` for simulating new tissues, and `pandas` and `matplotlib` for the tutorials.

## Usage

### Input

The input is a csv file with one row per cell. The columns `x`, `y` and `cell_type` are required. `cell_id` and `sample` are optional. If `sample` is missing, all cells are treated as one sample. Other columns are ignored.

```
cell_id,sample,x,y,cell_type
c1,tissue1,10.2,33.1,T cell
c2,tissue1,11.0,32.4,tumor
```

### Command-line tool

```bash
sketchsearch cells.csv -o neighbors.csv                                  # exact search, every cell is a query
sketchsearch cells.csv --method lsh --query-samples tissue3 -o out.csv   # cells in tissue3 against all other samples
sketchsearch cells.csv --query-ids my_cells.txt --top 20 -o out.csv      # selected cells, 20 matches each
sketchsearch cells.csv --save-profiles profiles.csv --no-search          # compute and save profiles only
sketchsearch --help                                                      # all options
```

| option | default | description |
|---|---|---|
| `--method` | `exact` | `exact`, `lsh`, `wmh_scan`, `binary_minhash`, `kdtree`, `kmeans`, `faiss`, `hnsw` |
| `--neighbors` | 25 | number of neighbors in each profile |
| `--top` | 10 | number of matches returned per query |
| `--query-samples` | | use the cells of these samples as queries and search the remaining samples |
| `--query-ids` | | text file with one `cell_id` per line to use as queries; combined with `--query-samples`, only the listed cells of those samples are used as queries and the remaining samples are searched |
| `--K`, `--bands`, `--rows` | 64, 8, 8 | signature length and LSH banding (`bands` x `rows` must equal `K`) |
| `--save-profiles` | | also write every cell's profile to a csv file |

Any number of cell types is supported. A cell is never returned as its own match.

### Output

One row per query and rank, with the columns `query_id`, `query_sample`, `rank`, `neighbor_id`, `neighbor_sample`, `score` and `method_score`. `score` is the exact weighted Jaccard similarity for every method, so results from different methods can be compared directly. `method_score` is the value the method used for ranking. For the signature scans this is an estimate.

## Reproducing the project experiments

The full study runs with `run_all.py`, which requires a clone of the repository. [reproduce/README.md](reproduce/README.md) is the step-by-step guide to rerunning everything, the main study, the hexagonal ring profiles and the tutorials, with the saved results kept in the repository:

```bash
git clone https://github.com/sdharma5/sketchsearch.git
cd sketchsearch
pip install -r requirements.txt
python run_all.py --folder /path/to/project                        # all steps, synthetic data, validation split
python run_all.py --folder /path/to/project --steps minhash lsh    # selected steps only
```

In Google Colab, `run_all.ipynb` mounts Google Drive and runs the same command. The project folder contains `data/` (one subfolder per dataset) and `results/`.

| step | module | output |
|---|---|---|
| `tissues` | `sketchsearch/tissues.py` | simulated tissues and profiles: `data/<dataset>/profiles.npy`, `ids.npy`, `samples.npy`, `regions.npy` |
| `splits` | `sketchsearch/exact.py` | `split.json` for each dataset, separating index, validation and test samples |
| `minhash` | `sketchsearch/minhash.py` | weighted and binary MinHash signatures, weighted MinHash scan results, chosen $K$ |
| `lsh` | `sketchsearch/lsh.py` | LSH tuning on one dataset and results for the chosen setting on all datasets |
| `exact` | `sketchsearch/exact.py` | exact search results, used as the answer key for every other method |
| `team` | `sketchsearch/exact.py` | one combined results table and summary plots |
| `comparison` | `sketchsearch/comparison.py` | LSH compared with k-means, k-d tree, HNSW and FAISS |
| `settings` | `sketchsearch/banding.py`, `sketchsearch/settings.py` | the LSH setting for each dataset size, picked on the validation split: `results/synthetic/chosen_settings.json` |
| `costs` | `sketchsearch/costs.py` | every method on every dataset with one cost rule (Table 1 of the report), in `results/synthetic/final/`; with `--split test`, also `sketchsearch/test_report.py` and `sketchsearch/region_by_group.py` |
| `hexagon` | `sketchsearch/hexagon.py` | hexagonal ring profiles: arrangement test, region agreement, cost and fast search, in `results/synthetic/hexagon/` |
| `types` | `sketchsearch/gen_types.py`, `sketchsearch/types_suite.py` | datasets with 50 and 200 cell types and every method on them (Section 4.2), in `results/synthetic_types/`. Takes hours, so it runs only with `--steps types` |

Steps always run in this order. Steps that create data skip anything that already exists, so dataset folders, splits and signature files are never overwritten. The CODEX numbers in Table 2 of the report come from `python reproduce/codex_mouse_spleen.py` and `python reproduce/codex_colorectal_cancer.py`.

**Settings.** `sketchsearch/config.py` defines the project folder, the data source (`'synthetic'` or `'real'`) and the split (`'val'` or `'test'`). These can also be set with the `run_all.py` flags. All other settings are at the top of each module. Every setting was chosen on the validation queries only. The test split is meant to be run once, at the end.

## Hexagonal ring profiles

A neighborhood profile records the composition of a cell's neighborhood but not its arrangement, so a neighborhood with tumor cells at its center and one with tumor cells along one side have the same profile. The `hexagon` module adds profiles that also record where the cell types lie. Each cell is surrounded by a hexagonal grid of 19 bins in three rings, scaled by its distance to its 6th nearest neighbor, and the cell types are counted in each bin. The main profile type, *Rings with direction*, keeps the six bins of the middle ring separate and is compared under all six rotations of that ring with weighted Jaccard similarity.

On synthetic test neighborhoods whose layouts cannot be distinguished by composition, 0.739 of the 10 best matches with Rings with direction have the same layout as the query, against 0.331 with the standard profile (0.333 is chance). Region agreement on the simulated tissues is unchanged (0.879 against 0.877). The method and results are described on the [documentation page](https://sketchsearch.readthedocs.io/en/latest/hexagon.html).

The `hexagon` step of `run_all.py` runs the analysis. The arrangement test needs no data and takes under a minute. Region agreement, cost and the fast search use the simulated tissues and are skipped if those are missing:

```bash
python run_all.py --folder /path/to/project --steps hexagon
```

[reproduce/README.md](reproduce/README.md) lists the values each part should print and the saved results behind the report, and the [tutorial](https://sketchsearch.readthedocs.io/en/latest/notebooks/tutorials/hexagon.html) walks through the arrangement test.

## Validation

On the `n1000_seed0` dataset (validation split), the package reproduces the results saved from our original notebooks exactly. The signatures, exact answer keys, LSH results and all weighted MinHash scan results match on every query. Timings depend on the machine.

## Documentation

Tutorials and full documentation are available at https://sketchsearch.readthedocs.io. The tutorials comprise a quick start on simulated data and two applications to published CODEX data, the mouse spleen (Goltsev et al., 2018) and colorectal cancer (Schürch et al., 2020), and a tutorial on hexagonal ring profiles. To build the documentation locally:

```bash
pip install -r docs/requirements.txt
cd docs && make html
```

## Authors

Sai, Yash and Shaker

For questions or problems, please open an issue on GitHub.
