"""Sai's part: the LSH index.
run() tunes on DATASET, then runs the chosen K, b, r on every dataset."""

from . import config
from .shared import *

FOLDER = config.FOLDER


# 2. Settings
# - `DATA_SOURCE`: same switch as in Yash's notebook, `'synthetic'` or `'real'`.
# - `DATASET`: the one dataset to tune on. Then section 13 runs the chosen setting on the rest.
# - `SPLIT`: always `'val'` while tuning. Use `'test'` only once, at the end, after the settings are fixed.
# - Shaker's `signatures_K32.npy`, `_K64`, `_K128` have to be in the dataset folder. The minhash step makes them.
import numpy as np
import json
import csv
import os
import time
import tracemalloc

DATA_SOURCE = config.DATA_SOURCE   # 'synthetic' or 'real', set in config.py
DATASET = 'n10000_seed0'          # tune on this one
SPLIT = config.SPLIT   # 'val' while tuning, 'test' only at the end, set in config.py

K_LIST = [32, 64, 128]   # fingerprint lengths to compare
N_TYPES = 10             # type0 ... type9
N_NEIGHBORS = 25         # cells in each neighborhood
TOP = 10                 # how many results to return
N_QUERIES = 200          # queries per split (set by Yash's split.json)

DATA_FOLDERS = {'synthetic': FOLDER + '/data',            # simulated tissues
                'real': FOLDER + '/data/real'}
DATA_FOLDER = DATA_FOLDERS[DATA_SOURCE]
DATA_DIR = DATA_FOLDER + '/' + DATASET
RESULTS = FOLDER + '/results/' + DATA_SOURCE
OUT_FOLDER = RESULTS + '/lsh'



# 5. Fingerprints for K = 32, 64, 128
# These are Shaker's weighted MinHash signatures (`signatures_K32.npy`, `_K64`, `_K128`), made by the minhash step and saved in each dataset folder.
#
# Fingerprints are for every row of the data file, in file order. Then the index and query rows are picked out.
# load shaker's signatures for this K
def get_fingerprints(data_dir, data, K):
    path = data_dir + '/signatures_K' + str(K) + '.npy'
    if not os.path.exists(path):
        raise FileNotFoundError(path + ' is missing, run the minhash step first')
    return np.load(path).tolist()

# keep only the fingerprints for these rows
def pick_sigs(all_sigs, rows):
    picked = []
    for row in rows:
        picked.append(all_sigs[row])
    return picked


# Check: matching positions = exact similarity (roughly)
# The fraction of positions where two fingerprints match should be close to the exact weighted Jaccard. Longer fingerprints should have smaller error.
# fraction of positions where two fingerprints match
def estimate(sig1, sig2):
    same = 0
    for k in range(len(sig1)):
        if sig1[k] == sig2[k]:
            same += 1
    return same / len(sig1)


# 7. Build the LSH index
# Cut each fingerprint into b chunks of r numbers. For each chunk position, keep a dictionary from chunk to list of neighborhoods with that chunk. Same idea as the k-mer index in HW2.
#
# Buckets store positions in the index (0, 1, 2, ...), not IDs.
#
# `index_size` counts what the index keeps to answer queries: the buckets (8 bytes per number in a chunk, 8 per stored position), plus the counts, row sums and IDs needed for exact re-scoring.
# cut each fingerprint into b bands of r numbers and bucket the rows by band
def build_index(sigs, b, r):
    buckets_list = []
    for j in range(b):
        buckets = {}
        for pos in range(len(sigs)):
            key = tuple(sigs[pos][j * r:(j + 1) * r])
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(pos)
        buckets_list.append(buckets)
    return buckets_list

# bytes the index needs: the buckets plus what re-scoring needs
def index_size(buckets_list, r, index, index_sums):
    size = 0
    for buckets in buckets_list:
        for key in buckets:
            size += r * 8                     # the chunk itself
            size += len(buckets[key]) * 8     # the positions stored in it
    size += index['counts'].nbytes + index_sums.nbytes + index['ids'].nbytes
    return size


# 8. Search with the index
# 1. Look up each of the query's chunks and collect every neighborhood found. A set removes duplicates.
# 2. Re-score only those candidates with Yash's exact `weighted_jaccard_many`, on counts, so scores match the answer key exactly.
# 3. Keep the top 10 with Yash's `top10` (higher score first, then smaller ID). If there are fewer than 10 candidates, return fewer. No falling back to the slow way.
#
# Returns `(ids, scores, n_candidates)`, which is what Yash's `run_queries` expects.
# collect everything that shares a bucket with the query, then score those exactly
def lsh_search(buckets_list, q_sig, q_counts, b, r, index, index_sums):
    candidates = set()
    for j in range(b):
        key = tuple(q_sig[j * r:(j + 1) * r])
        if key in buckets_list[j]:
            for pos in buckets_list[j][key]:
                candidates.add(pos)

    if len(candidates) == 0:
        return [], [], 0

    cand = sorted(candidates)
    scores = weighted_jaccard_many(q_counts, index['counts'][cand], index_sums[cand])
    best = top10(scores, index['ids'][cand])
    best_pos = []
    for x in best:
        best_pos.append(cand[x])
    return index['ids'][best_pos], scores[best], len(cand)


# 13. Run the chosen setting on every dataset
# Same steps as above for every dataset folder: load, fingerprints, answer key, build, search, grade. Saves in Yash's format:
# - `<dataset>_<split>.csv`: one row per query, method `lsh_rerank`
# - `summary_<split>.csv`: one summary row per dataset, including peak query memory. Yash's team table reads this file.
# run one LSH setting on one dataset and grade it
def run_lsh_on(name, K, b, r):
    data_dir = DATA_FOLDER + '/' + name
    d = load_dataset(data_dir)
    p = apply_split(d, load_split(data_dir))
    idx = p['index']
    qs = p[SPLIT]
    sums = idx['counts'].sum(axis=1, dtype=np.float64)
    n_idx = len(idx['ids'])

    all_sigs = get_fingerprints(data_dir, d, K)
    i_sigs = pick_sigs(all_sigs, idx['rows'])
    q_sigs = pick_sigs(all_sigs, qs['rows'])

    def exact_one(i):
        return exact_weighted_search(qs['counts'][i], idx, sums)
    ref = run_queries(exact_one, qs['ids'])

    start = time.perf_counter()
    buckets_list = build_index(i_sigs, b, r)
    build_s = time.perf_counter() - start

    def search(i):
        return lsh_search(buckets_list, q_sigs[i], qs['counts'][i], b, r, idx, sums)

    res = run_queries(search, qs['ids'])
    check_results(res)
    save_results(OUT_FOLDER + '/' + name + '_' + SPLIT + '.csv', {'lsh_rerank': res})

    agree = None
    if idx['regions'] is not None:
        agree = region_agreement(res, qs['regions'], idx)
    seed, noise = seed_and_noise(name)
    row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': SPLIT,
           'n_index': n_idx, 'n_features': N_TYPES, 'seed': seed, 'noise_pct': noise, 'k': TOP,
           'method': 'lsh_rerank', 'config': 'K=' + str(K) + ',b=' + str(b) + ',r=' + str(r),
           'reference': 'exact_weighted', 'build_s': build_s,
           'index_bytes': index_size(buckets_list, r, idx, sums),
           'peak_query_bytes': peak_memory(search, min(20, len(qs['ids'])))}
    row.update(summarize(evaluate(ref, res), res, n_idx, agree))
    return row


def run():
    # 4. Load the data and split
    # - index: every neighborhood from an index sample. These go in the buckets.
    # - queries: exactly the query IDs in `split.json` for this split.
    #
    # IDs are shuffled, so an ID is not a row number. `index['rows']` remembers where each one sits in the data files.
    # load the tuning dataset and split it
    data = load_dataset(DATA_DIR)
    parts = apply_split(data, load_split(DATA_DIR))
    index = parts['index']
    queries = parts[SPLIT]
    index_sums = index['counts'].sum(axis=1, dtype=np.float64)    # saved once, used when re-scoring
    n_index = len(index['ids'])

    print(DATASET, ':', n_index, 'in the index,', len(queries['ids']), SPLIT, 'queries')
    print('example (counts out of 25):', index['counts'][0])

    # fingerprints for each K
    index_sigs = {}
    query_sigs = {}
    sketch_s = {}
    for K in K_LIST:
        start = time.perf_counter()
        all_sigs = get_fingerprints(DATA_DIR, data, K)
        sketch_s[K] = time.perf_counter() - start
        index_sigs[K] = pick_sigs(all_sigs, index['rows'])
        query_sigs[K] = pick_sigs(all_sigs, queries['rows'])
        print('K =', K, 'fingerprints took', round(sketch_s[K], 2), 'seconds')

    # check that matching positions are close to the exact similarity
    for K in K_LIST:
        errors = []
        for i in range(20):
            exact = weighted_jaccard_many(queries['counts'][i], index['counts'][:50], index_sums[:50])
            for j in range(50):
                guess = estimate(query_sigs[K][i], index_sigs[K][j])
                errors.append(abs(exact[j] - guess))
        print('K =', K, ' average error =', round(sum(errors) / len(errors), 3))

    # 6. The answer key
    # The slow way: score every neighborhood with Yash's `exact_weighted_search`, for the same queries. If Yash has already saved an answer key for this dataset and split, check that it matches.
    # exact answer key for the same queries
    def exact(i):
        return exact_weighted_search(queries['counts'][i], index, index_sums)

    start = time.perf_counter()
    reference = run_queries(exact, queries['ids'])
    print('exact search took', round(time.perf_counter() - start, 2), 'seconds for', len(reference), 'queries')

    yash_file = RESULTS + '/exact/reference/' + DATASET + '_' + SPLIT + '.csv'
    if os.path.exists(yash_file):
        theirs = load_results(yash_file, 'exact_weighted')
        same = 0
        for a, b in zip(reference, theirs):
            if a['result_ids'] == b['result_ids'] and a['scores'] == b['scores']:
                same += 1
        print('matches Yash\'s answer key on', same, 'of', len(theirs), 'queries')
    else:
        print('no saved answer key from Yash for this split yet (that is fine)')

    # 9. Try every K and every way of cutting the fingerprint
    # For K = 64: 64 chunks of 1, 32 of 2, 16 of 4, 8 of 8, 4 of 16, 2 of 32, 1 of 64. Same idea for 32 and 128.
    #
    # Graded with Yash's `evaluate` and `summarize`:
    # - recall_id: share of the true top 10 found, by ID
    # - recall_score: same, but an equally-similar neighborhood also counts. There are lots of ties, since counts are out of 25.
    # - checked: share of the index scored
    # - median / p95: milliseconds per query
    # - short: queries that got fewer than 10 results
    # - size: index size in MB
    # try every K and every way to cut it into bands
    seed, noise = seed_and_noise(DATASET)

    table = []
    for K in K_LIST:
        bandings = []
        for r in range(1, K + 1):
            if K % r == 0:
                bandings.append((K // r, r))

        for b, r in bandings:
            start = time.perf_counter()
            buckets_list = build_index(index_sigs[K], b, r)
            build_s = time.perf_counter() - start

            def search(i):
                return lsh_search(buckets_list, query_sigs[K][i], queries['counts'][i], b, r, index, index_sums)

            results = run_queries(search, queries['ids'])
            check_results(results)
            per_query = evaluate(reference, results)       # scores are already exact, so no re-scoring needed
            agree = None
            if index['regions'] is not None:
                agree = region_agreement(results, queries['regions'], index)

            row = {'data_source': DATA_SOURCE, 'dataset': DATASET, 'split': SPLIT,
                   'n_index': n_index, 'n_features': N_TYPES, 'seed': seed, 'noise_pct': noise, 'k': TOP,
                   'method': 'lsh_rerank', 'config': 'K=' + str(K) + ',b=' + str(b) + ',r=' + str(r),
                   'reference': 'exact_weighted',
                   'build_s': build_s, 'index_bytes': index_size(buckets_list, r, index, index_sums)}
            row.update(summarize(per_query, results, n_index, agree))
            row['K'] = K
            row['b'] = b
            row['r'] = r
            table.append(row)
            print(f"K={K:3d} b={b:3d} r={r:3d}  recall_id={row['recall_id_mean']:.3f}  "
                  f"recall_score={row['recall_score_mean']:.3f}  checked={row['candidate_fraction_mean']:.3f}  "
                  f"median={row['query_ms_median']:.3f} ms  p95={row['query_ms_p95']:.3f} ms  "
                  f"short={row['queries_with_missing']:3d}  size={row['index_bytes'] / 1e6:.2f} MB")
        print()

    exact_row = summarize(evaluate(reference, reference), reference, n_index)
    print('for comparison, exact scan: median', round(exact_row['query_ms_median'], 3), 'ms')

    # 10. Save the tuning table
    # Same columns as Yash's summary file. The `config` column says which K, b and r each row used.
    # save the tuning table
    rows_to_save = []
    for row in table:
        copy = dict(row)
        del copy['K']          # K, b and r are already in the config column
        del copy['b']
        del copy['r']
        rows_to_save.append(copy)
    write_summary(OUT_FOLDER + '/' + DATASET + '_' + SPLIT + '_tuning.csv', rows_to_save)
    print('saved', OUT_FOLDER + '/' + DATASET + '_' + SPLIT + '_tuning.csv')

    # 11. Plots
    # Left: the theory for K = 64. Chance two neighborhoods land in the same bucket at least once is `1 - (1 - s^r)^b`.
    # Right: what actually happened, one line per K.
    # s-curves and recall vs candidates plots
    import matplotlib.pyplot as plt

    s_values = []
    for i in range(101):
        s_values.append(i / 100)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    for row in table:
        if row['K'] != 64:
            continue
        b = row['b']
        r = row['r']
        chance = []
        for s in s_values:
            chance.append(1 - (1 - s ** r) ** b)
        ax[0].plot(s_values, chance, label='b=' + str(b) + ', r=' + str(r))
    ax[0].set_xlabel('weighted Jaccard similarity')
    ax[0].set_ylabel('chance of being a candidate')
    ax[0].set_title('S-curves (theory, K=64)')
    ax[0].legend(fontsize=7)

    for K in K_LIST:
        x = []
        y = []
        for row in table:
            if row['K'] == K:
                x.append(row['candidate_fraction_mean'])
                y.append(row['recall_id_mean'])
        ax[1].plot(x, y, 'o-', label='K=' + str(K))
    ax[1].set_xlabel('fraction of neighborhoods checked')
    ax[1].set_ylabel('recall@10 (by ID)')
    ax[1].set_title('Recall vs candidates  [' + DATA_SOURCE + ', ' + DATASET + ']')
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(OUT_FOLDER + '/' + DATASET + '_' + SPLIT + '_recall_vs_candidates.png', dpi=150)
    plt.show()

    # 12. Pick the setting
    # Pick using validation queries only, then don't change it before testing. Look at the table above: the cheapest row (smallest "checked") that still gets high recall.
    # the setting we picked from the table
    K = 64   # change after looking at the table
    b = 8
    r = 8

    # run that setting on every dataset
    summary_rows = []
    for name in list_datasets(DATA_FOLDER):
        row = run_lsh_on(name, K, b, r)
        summary_rows.append(row)
        print(f"{name:22s} recall_id={row['recall_id_mean']:.3f}  recall_score={row['recall_score_mean']:.3f}  "
              f"checked={row['candidate_fraction_mean']:.3f}  median={row['query_ms_median']:.3f} ms")
        write_summary(OUT_FOLDER + '/summary_' + SPLIT + '.csv', summary_rows)
    print('saved', OUT_FOLDER + '/summary_' + SPLIT + '.csv')
