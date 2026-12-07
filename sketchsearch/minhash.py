"""Shaker's part: weighted MinHash, binary MinHash and the signature scan.
run() signs every dataset, checks the signatures, grades the scans and picks K."""

from . import config
from .shared import *

FOLDER = config.FOLDER


# 2. Settings
# - `DATA_SOURCE`: same switch as Yash's and Sai's notebooks.
# - `EXAMPLE`: the dataset used for the checks and plots in sections 7 and 8.
# - K = 32 and K = 64 are just the first columns of K = 128, so the comparison between K is fair.
import numpy as np
import json
import csv
import os
import time
import tracemalloc

DATA_SOURCE = config.DATA_SOURCE   # 'synthetic' or 'real', set in config.py
EXAMPLE = 'n10000_seed0'
SPLIT = config.SPLIT   # 'val' while tuning, 'test' only at the end, set in config.py

N_TYPES = 10           # type0 ... type9
N_NEIGHBORS = 25       # cells in each neighborhood
TOP = 10               # how many results to return
N_QUERIES = 200        # queries per split (set by Yash's split.json)
SEED = 42              # hash seed for every signature
K_LIST = [32, 64, 128]
K_MAX = 128
OVERWRITE = False      # signature files that already exist are skipped

DATA_FOLDERS = {'synthetic': FOLDER + '/data',            # simulated tissues
                'real': FOLDER + '/data/real'}
DATA_FOLDER = DATA_FOLDERS[DATA_SOURCE]
RESULTS = FOLDER + '/results/' + DATA_SOURCE
OUT_FOLDER = RESULTS + '/minhash'
os.makedirs(OUT_FOLDER, exist_ok=True)


# 4. Hash parameters (seed 42, the same for every profile)
# Weighted MinHash needs, for each hash position i (0 to 127) and each cell type d: `r ~ Gamma(2,1)`, `c ~ Gamma(2,1)`, `beta ~ Uniform(0,1)`.
#
# Binary MinHash needs one random number `u ~ Uniform(0,1)` per position and type, which is just a random order of the types.
# random numbers for every hash position and type, made once with seed 42
def make_hash_parameters(n_types, k_max, seed):
    rng = np.random.RandomState(seed)
    params = {}
    params['r'] = rng.gamma(2.0, 1.0, size=(k_max, n_types))
    params['c'] = rng.gamma(2.0, 1.0, size=(k_max, n_types))
    params['beta'] = rng.uniform(0.0, 1.0, size=(k_max, n_types))
    params['binary_u'] = rng.uniform(0.0, 1.0, size=(k_max, n_types))
    return params

# the one set of hash numbers everyone uses
HASH = make_hash_parameters(N_TYPES, K_MAX, SEED)


# 5. Weighted MinHash
# For each hash position i, for each type d with weight S_d > 0:
# - `t = floor(ln(S_d) / r + beta)`
# - `ln(a) = ln(c) - r * (t - beta) - r`
#
# The type with the smallest a wins, and the hash value is the pair (winning type, its t). Two profiles get the same pair with chance equal to their weighted Jaccard, so the fraction of matching positions estimates the similarity.
#
# The pair is stored as one whole number: `type * 2^32 + (t mod 2^32)`.
#
# First a slow version with plain loops for one profile, then a fast numpy version for all rows. They have to give the same numbers.
TWO_TO_32 = 2 ** 32

# store (type, t) as one int64
def pack_pair(best_type, best_t):
    best_type = np.asarray(best_type, dtype=np.int64)
    best_t = np.asarray(best_t, dtype=np.int64)
    return best_type * TWO_TO_32 + np.mod(best_t, TWO_TO_32)    # mod makes negative t positive

# weighted minhash for one profile with plain loops, used to check the fast version
def icws_slow(profile, hash_params, k):
    signature = []
    for i in range(k):
        best_type = -1
        best_t = 0
        best_log_a = np.inf
        for d in range(len(profile)):
            if profile[d] <= 0:
                continue                      # types not present can never win
            r = hash_params['r'][i, d]
            c = hash_params['c'][i, d]
            beta = hash_params['beta'][i, d]
            t = np.floor(np.log(profile[d]) / r + beta)
            log_a = np.log(c) - r * (t - beta) - r
            if log_a < best_log_a:
                best_log_a = log_a
                best_type = d
                best_t = int(t)
        signature.append(int(pack_pair(best_type, best_t)))
    return np.array(signature, dtype=np.int64)

# weighted minhash for all rows at once with numpy
def weighted_minhash(profiles, hash_params, k):
    n_rows = profiles.shape[0]
    signatures = np.zeros((n_rows, k), dtype=np.int64)
    present = profiles > 0
    log_weight = np.zeros(profiles.shape)
    log_weight[present] = np.log(profiles[present])
    row_numbers = np.arange(n_rows)

    for i in range(k):
        r = hash_params['r'][i]                     # one value per type, same for every row
        c = hash_params['c'][i]
        beta = hash_params['beta'][i]
        t = np.floor(log_weight / r + beta)         # (rows, types)
        log_a = np.log(c) - r * (t - beta) - r
        log_a[~present] = np.inf                    # absent types cannot win
        best_type = np.argmin(log_a, axis=1)
        best_t = t[row_numbers, best_type]
        signatures[:, i] = pack_pair(best_type, best_t)
    return signatures


# 6. Binary MinHash
# A profile becomes the set of types that are present (count > 0). For each position, the signature value is the present type with the smallest `u`. That's ordinary MinHash, so the chance two sets agree at a position equals their binary Jaccard.
#
# Values are type numbers 0 to 9, so they're saved as int8.
# normal minhash on the set of types that are present
def binary_minhash(profiles, hash_params, k):
    n_rows = profiles.shape[0]
    signatures = np.zeros((n_rows, k), dtype=np.int8)
    present = profiles > 0
    for i in range(k):
        u = hash_params['binary_u'][i]
        values = np.where(present, u, np.inf)               # absent types get infinity
        signatures[:, i] = np.argmin(values, axis=1)        # present type with the smallest u
    return signatures


# 7. Sign every dataset and save
# For each dataset folder, saves:
# - `signatures_K32.npy`, `signatures_K64.npy`, `signatures_K128.npy` (weighted, int64)
# - `binary_signatures_K32.npy`, `binary_signatures_K64.npy`, `binary_signatures_K128.npy` (binary, int8)
# - `sketch_parameters.npz` (the random numbers, so anyone can sign a new profile the same way)
#
# One row per row of `profiles.npy`, same order. Files that already exist are skipped.
# make and save all the signature files for one dataset folder
def sign_dataset(data_dir, hash_params, k_list, overwrite=False):
    profiles = np.load(data_dir + '/profiles.npy')
    timings = []
    for k in k_list:
        weighted_path = data_dir + '/signatures_K' + str(k) + '.npy'
        binary_path = data_dir + '/binary_signatures_K' + str(k) + '.npy'
        if os.path.exists(weighted_path) and os.path.exists(binary_path) and not overwrite:
            continue

        start = time.perf_counter()
        weighted = weighted_minhash(profiles, hash_params, k)
        weighted_s = time.perf_counter() - start

        start = time.perf_counter()
        binary = binary_minhash(profiles, hash_params, k)
        binary_s = time.perf_counter() - start

        np.save(weighted_path, weighted)
        np.save(binary_path, binary)
        timings.append([os.path.basename(data_dir), k, len(profiles), weighted_s, binary_s])

    np.savez(data_dir + '/sketch_parameters.npz', r=hash_params['r'], c=hash_params['c'],
             beta=hash_params['beta'], binary_u=hash_params['binary_u'], seed=SEED)
    return timings


# 10. Signature scan
# Compare the query's signature with every indexed signature. Score = fraction of positions that match. Keep the top 10 by Yash's `top10` (highest score first, then smallest ID).
#
# Returns `(ids, scores, n_candidates)` like every other method. `n_candidates` is the whole index, because a scan looks at everything. The scores are estimates, so grading re-scores the results exactly with `exact_scores_for`.
#
# The same function works for weighted and binary signatures.
# compare the query signature to every signature, keep the 10 with the most matches
def signature_scan(q_sig, index_sigs, index_ids):
    estimated = (index_sigs == q_sig).sum(axis=1) / index_sigs.shape[1]
    best = top10(estimated, index_ids)
    return index_ids[best], estimated[best], len(index_ids)


# 11. Grade both scans on every dataset
# For every dataset and every K:
# - `wmh_scan` (weighted signatures) graded against Yash's `exact_weighted` answer key
# - `binary_minhash` (binary signatures) graded against `exact_binary`, since that is what binary MinHash estimates
#
# `build_s` is the time to make the signatures for the index rows. `index_bytes` is the signatures plus IDs.
#
# Saves `<dataset>_<split>.csv` (one row per query, method name includes K) and `summary_<split>.csv` for Yash's team table.
# run both signature scans for every K on one dataset and grade them
def grade_dataset(name, k_list):
    data_dir = DATA_FOLDER + '/' + name
    data = load_dataset(data_dir)
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts[SPLIT]
    n_index = len(index['ids'])
    seed, noise = seed_and_noise(name)

    index_sums = index['counts'].sum(axis=1, dtype=np.float64)
    index_bits = to_bits(index['counts'])
    index_sizes = ONES[index_bits].astype(np.float64)
    q_bits = to_bits(queries['counts'])
    index_profiles = index['counts'] / N_NEIGHBORS

    def exact_w(i):
        return exact_weighted_search(queries['counts'][i], index, index_sums)
    def exact_b(i):
        return exact_binary_search(q_bits[i], index_bits, index_sizes, index['ids'])
    # answer keys for both kinds of similarity
    references = {'weighted': run_queries(exact_w, queries['ids']),
                  'binary': run_queries(exact_b, queries['ids'])}

    rows = []
    all_results = {}
    # for each K and kind: time the signing, run the scan, grade with exact scores
    for k in k_list:
        for method, kind, file_start in [('wmh_scan', 'weighted', '/signatures_K'),
                                         ('binary_minhash', 'binary', '/binary_signatures_K')]:
            sigs = np.load(data_dir + file_start + str(k) + '.npy')
            index_sigs = sigs[index['rows']]
            query_sigs = sigs[queries['rows']]

            start = time.perf_counter()
            if kind == 'weighted':
                weighted_minhash(index_profiles, HASH, k)
            else:
                binary_minhash(index_profiles, HASH, k)
            build_s = time.perf_counter() - start

            def search(i):
                return signature_scan(query_sigs[i], index_sigs, index['ids'])

            results = run_queries(search, queries['ids'])
            check_results(results)
            exact_scores = exact_scores_for(results, queries['counts'], index, kind)
            agree = None
            if index['regions'] is not None:
                agree = region_agreement(results, queries['regions'], index)

            row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': SPLIT,
                   'n_index': n_index, 'n_features': N_TYPES, 'seed': seed, 'noise_pct': noise, 'k': TOP,
                   'method': method, 'config': 'K=' + str(k) + ',seed=' + str(SEED),
                   'reference': 'exact_' + kind, 'build_s': build_s,
                   'index_bytes': index_sigs.nbytes + index['ids'].nbytes,
                   'peak_query_bytes': peak_memory(search, min(20, len(queries['ids'])))}
            row.update(summarize(evaluate(references[kind], results, exact_scores), results, n_index, agree))
            rows.append(row)
            all_results[method + '_K' + str(k)] = results

    save_results(OUT_FOLDER + '/' + name + '_' + SPLIT + '.csv', all_results)
    return rows


def run():
    # look at the hash numbers
    print('hash position 0, r for each type:', np.round(HASH['r'][0], 3))

    # sign every dataset and save how long it took
    all_timings = []
    for name in list_datasets(DATA_FOLDER):
        timings = sign_dataset(DATA_FOLDER + '/' + name, HASH, K_LIST, OVERWRITE)
        for t in timings:
            print(t[0], 'K =', t[1], ' weighted', round(t[3], 3), 's  binary', round(t[4], 3), 's')
        all_timings.extend(timings)
    print('signed', len(list_datasets(DATA_FOLDER)), 'folders')

    if len(all_timings) > 0:
        f = open(OUT_FOLDER + '/sketch_build_times.csv', 'w', newline='')
        writer = csv.writer(f)
        writer.writerow(['dataset', 'k', 'n_rows', 'weighted_s', 'binary_s'])
        for t in all_timings:
            writer.writerow(t)
        f.close()

    # 8. Checks on the example dataset
    # 1. fast and slow weighted MinHash give the same numbers (200 random rows)
    # 2. identical profiles get identical signatures
    # 3. K = 32 and K = 64 are the first columns of K = 128
    # 4. on random pairs, the fraction of matching positions is close to the exact similarity, and the error shrinks with K. Theory says the error spread is about `sqrt(J(1-J)/K)`.
    # checks on the example dataset
    example_dir = DATA_FOLDER + '/' + EXAMPLE
    profiles = np.load(example_dir + '/profiles.npy')
    weighted_128 = np.load(example_dir + '/signatures_K128.npy')
    binary_128 = np.load(example_dir + '/binary_signatures_K128.npy')
    rng = np.random.RandomState(SEED)

    # check 1
    bad = 0
    for row in rng.choice(len(profiles), size=200, replace=False):
        if not np.array_equal(icws_slow(profiles[row], HASH, K_MAX), weighted_128[row]):
            bad += 1
    print('check 1: rows where fast and slow differ:', bad, 'of 200')

    # check 2
    first_row = {}
    bad = 0
    for row in range(len(profiles)):
        key = tuple(profiles[row])
        if key not in first_row:
            first_row[key] = row
            continue
        twin = first_row[key]
        if not np.array_equal(weighted_128[row], weighted_128[twin]) or not np.array_equal(binary_128[row], binary_128[twin]):
            bad += 1
    print('check 2: identical profiles with different signatures:', bad)

    # check 3
    bad = 0
    for k in K_LIST:
        if not np.array_equal(np.load(example_dir + '/signatures_K' + str(k) + '.npy'), weighted_128[:, :k]):
            bad += 1
        if not np.array_equal(np.load(example_dir + '/binary_signatures_K' + str(k) + '.npy'), binary_128[:, :k]):
            bad += 1
    print('check 3: signature files that are not nested:', bad)

    # check 4
    rows_a = rng.randint(0, len(profiles), size=20000)
    rows_b = rng.randint(0, len(profiles), size=20000)
    keep = rows_a != rows_b
    rows_a = rows_a[keep]
    rows_b = rows_b[keep]

    exact_w = np.minimum(profiles[rows_a], profiles[rows_b]).sum(axis=1) / np.maximum(profiles[rows_a], profiles[rows_b]).sum(axis=1)
    present_a = profiles[rows_a] > 0
    present_b = profiles[rows_b] > 0
    exact_b = (present_a & present_b).sum(axis=1) / (present_a | present_b).sum(axis=1)

    est_w = {}
    est_b = {}
    print('check 4:', len(rows_a), 'random pairs')
    for k in K_LIST:
        est_w[k] = (weighted_128[rows_a, :k] == weighted_128[rows_b, :k]).mean(axis=1)
        est_b[k] = (binary_128[rows_a, :k] == binary_128[rows_b, :k]).mean(axis=1)
        err_w = est_w[k] - exact_w
        err_b = est_b[k] - exact_b
        theory = np.sqrt(np.mean(exact_w * (1 - exact_w) / k))
        print('  K =', k, ' weighted: mean error', round(float(np.mean(err_w)), 4),
              ' spread', round(float(np.std(err_w)), 4), '(theory', round(float(theory), 4), ')',
              '  binary: mean error', round(float(np.mean(err_b)), 4), ' spread', round(float(np.std(err_b)), 4))

    # 9. Sketch plots
    # 1. estimate vs exact similarity for each K, plus the average match rate in bins of exact similarity. It should sit on the diagonal.
    # 2. time to sign every row, by dataset size
    # 3. bytes per neighborhood: raw profile vs each signature
    # sketch plots (accuracy, signing time, storage)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.5))
    for p in range(len(K_LIST)):
        k = K_LIST[p]
        ax[p].scatter(exact_w, est_w[k], s=2, alpha=0.15)
        ax[p].plot([0, 1], [0, 1], color='black', linewidth=1)
        ax[p].set_xlabel('exact weighted Jaccard')
        ax[p].set_ylabel('fraction of positions that match')
        ax[p].set_title('Weighted MinHash, K = ' + str(k))

    edges = np.linspace(0, 1, 21)
    for label, exact_vals, est_vals in [('weighted', exact_w, est_w[128]), ('binary', exact_b, est_b[128])]:
        x = []
        y = []
        for j in range(20):
            in_bin = (exact_vals >= edges[j]) & (exact_vals < edges[j + 1])
            if in_bin.sum() >= 20:
                x.append((edges[j] + edges[j + 1]) / 2)
                y.append(est_vals[in_bin].mean())
        ax[3].plot(x, y, 'o-', label=label + ' MinHash (K=128)')
    ax[3].plot([0, 1], [0, 1], color='black', linewidth=1, label='perfect')
    ax[3].set_xlabel('exact Jaccard (weighted or binary)')
    ax[3].set_ylabel('average match rate')
    ax[3].set_title('Match rate vs exact similarity')
    ax[3].legend()
    plt.tight_layout()
    plt.savefig(OUT_FOLDER + '/sketch_accuracy.png', dpi=130)
    plt.show()

    if len(all_timings) > 0:
        plt.figure(figsize=(6, 4))
        for k in K_LIST:
            by_size = {}
            for t in all_timings:
                if t[1] == k and '_noise' not in t[0]:
                    if t[2] not in by_size:
                        by_size[t[2]] = []
                    by_size[t[2]].append(t[3])
            sizes = sorted(by_size)
            means = []
            for s in sizes:
                means.append(sum(by_size[s]) / len(by_size[s]))
            plt.plot(sizes, means, 'o-', label='weighted K=' + str(k))
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('rows signed')
        plt.ylabel('seconds')
        plt.title('Time to make the signatures')
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT_FOLDER + '/sketch_build_time.png', dpi=130)
        plt.show()

    labels = ['profile, float64', 'profile as counts']
    sizes = [N_TYPES * 8, N_TYPES]
    for k in K_LIST:
        labels.append('weighted K=' + str(k))
        sizes.append(k * 8)
        labels.append('binary K=' + str(k))
        sizes.append(k)
    for i in range(len(labels)):
        print(labels[i].ljust(20), sizes[i], 'bytes per neighborhood')
    plt.figure(figsize=(7, 4))
    plt.barh(labels, sizes)
    plt.xlabel('bytes per neighborhood')
    plt.title('Storage: raw profile vs signatures')
    plt.tight_layout()
    plt.savefig(OUT_FOLDER + '/storage_per_neighborhood.png', dpi=130)
    plt.show()

    # grade both scans on every dataset
    summary_rows = []
    for name in list_datasets(DATA_FOLDER):
        start = time.perf_counter()
        new_rows = grade_dataset(name, K_LIST)
        summary_rows.extend(new_rows)
        print(name, 'done in', round(time.perf_counter() - start, 1), 's')
        for row in new_rows:
            print(f"   {row['method']:15s} {row['config']:16s} recall_id={row['recall_id_mean']:.3f}  "
                  f"recall_score={row['recall_score_mean']:.3f}  median={row['query_ms_median']:.3f} ms")
        write_summary(OUT_FOLDER + '/summary_' + SPLIT + '.csv', summary_rows)
    print('saved', OUT_FOLDER + '/summary_' + SPLIT + '.csv')

    # 12. Choose K (validation only)
    # Rule, written down before looking at test numbers: for each method, the smallest K whose average validation recall_score over the clean n10000 datasets is at least 0.90. If none gets there, K = 128.
    #
    # After choosing, set `SPLIT = 'test'` and `K_LIST = [chosen K]` in section 2 and rerun once.
    # pick K using val only
    RECALL_TARGET = 0.90
    chosen = {}
    for method in ['wmh_scan', 'binary_minhash']:
        chosen[method] = 128
        for k in sorted(K_LIST):
            values = []
            for row in summary_rows:
                if row['method'] == method and row['config'].startswith('K=' + str(k) + ',') \
                        and row['dataset'].startswith('n10000_') and row['noise_pct'] == '0':
                    values.append(row['recall_score_mean'])
            if len(values) > 0 and sum(values) / len(values) >= RECALL_TARGET:
                chosen[method] = k
                break
    print('chosen K:', chosen)
    f = open(OUT_FOLDER + '/chosen_K.json', 'w')
    json.dump({'rule': 'smallest K with mean val recall_score >= 0.90 on clean n10000, else 128', 'chosen': chosen}, f, indent=1)
    f.close()

    # 13. Search plots
    # Left: recall vs median query time for each K on the clean n10000 datasets.
    # Right: recall vs label noise for K = 64 (only if the noisy datasets exist).
    # recall vs time and recall vs noise plots
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    for method, marker in [('wmh_scan', 'o'), ('binary_minhash', 's')]:
        x = []
        y = []
        for k in K_LIST:
            times = []
            recalls = []
            for row in summary_rows:
                if row['method'] == method and row['config'].startswith('K=' + str(k) + ',') \
                        and row['dataset'].startswith('n10000_') and row['noise_pct'] == '0':
                    times.append(row['query_ms_median'])
                    recalls.append(row['recall_score_mean'])
            if len(times) > 0:
                x.append(sum(times) / len(times))
                y.append(sum(recalls) / len(recalls))
                ax[0].annotate('K=' + str(k), (x[-1], y[-1]))
        ax[0].plot(x, y, marker=marker, label=method)
    ax[0].set_xlabel('median query time (ms)')
    ax[0].set_ylabel('recall@10 (by score)')
    ax[0].set_title('n10000, ' + SPLIT + ': accuracy vs time')
    ax[0].legend()

    for method, marker in [('wmh_scan', 'o'), ('binary_minhash', 's')]:
        by_noise = {}
        for row in summary_rows:
            if row['method'] == method and row['config'].startswith('K=64,') and row['dataset'].startswith('n10000_'):
                n = int(row['noise_pct'])
                if n not in by_noise:
                    by_noise[n] = []
                by_noise[n].append(row['recall_score_mean'])
        x = sorted(by_noise)
        y = []
        for n in x:
            y.append(sum(by_noise[n]) / len(by_noise[n]))
        ax[1].plot(x, y, marker=marker, label=method + ' K=64')
    ax[1].set_xlabel('cell labels replaced (%)')
    ax[1].set_ylabel('recall@10 (by score)')
    ax[1].set_title('n10000: recall vs label noise')
    ax[1].set_ylim(0, 1.02)
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(OUT_FOLDER + '/signature_scan_' + SPLIT + '.png', dpi=130)
    plt.show()
