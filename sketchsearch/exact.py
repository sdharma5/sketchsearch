"""Yash's part: exact search (the answer key), the split, and the team table.

make_splits() makes split.json for every dataset.
run_exact() runs both exact searches. team_table() puts everyone's results together.
The functions everyone uses are in shared.py."""

from . import config
from .shared import *

FOLDER = config.FOLDER


# 2. Settings
# `DATA_SOURCE` picks the data folder and the results folder, and is written into every result row so synthetic and real numbers never get mixed up.
import numpy as np
import json
import csv
import os
import time
import tracemalloc
import platform

N_TYPES = 10        # type0 ... type9
N_NEIGHBORS = 25    # cells in each neighborhood
TOP = 10            # how many results to return
N_QUERIES = 200     # queries per split
N_QUERY_SAMPLES = 2 # samples that go to validation, and the same number to test

DATA_SOURCE = config.DATA_SOURCE   # 'synthetic' or 'real', set in config.py
SPLIT = config.SPLIT   # 'val' while tuning, 'test' only at the end, set in config.py

DATA_FOLDERS = {'synthetic': FOLDER + '/data',            # simulated tissues
                'real': FOLDER + '/data/real'}
DATA_FOLDER = DATA_FOLDERS[DATA_SOURCE]    # one folder per dataset inside this
RESULTS = FOLDER + '/results/' + DATA_SOURCE
OUT_FOLDER = RESULTS + '/exact'


# 14. Run both exact methods on one dataset
# Also saves the answer key: `results/<source>/exact/reference/<dataset>_<split>.csv`. Sai's notebook checks its own exact search against this file.
#
# A method graded against itself must get recall 1 and loss 0. That checks the grading code, it isn't a finding. The last row grades binary against the weighted answer key: how much of the weighted top 10 does "which types are present" recover?
# run both exact searches on one dataset, grade them and save the answer key
def benchmark_dataset(data_dir, split_name):
    data = load_dataset(data_dir)
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts[split_name]
    Q = queries['counts']
    n_index = len(index['ids'])

    name = os.path.basename(data_dir.rstrip('/'))
    seed, noise = seed_and_noise(name)
    common = {'data_source': DATA_SOURCE, 'dataset': name, 'split': split_name,
              'n_index': n_index, 'n_features': N_TYPES, 'seed': seed,
              'noise_pct': noise, 'k': TOP}

    # build both indexes (just precomputing what each search needs)
    start = time.perf_counter()
    index_sums = index['counts'].sum(axis=1, dtype=np.float64)
    w_build = time.perf_counter() - start

    start = time.perf_counter()
    index_bits = to_bits(index['counts'])
    index_sizes = ONES[index_bits].astype(np.float64)
    b_build = time.perf_counter() - start
    Q_bits = to_bits(Q)

    # one search function per method, run_queries calls them with the query number
    def weighted(i):
        return exact_weighted_search(Q[i], index, index_sums)
    def binary(i):
        return exact_binary_search(Q_bits[i], index_bits, index_sizes, index['ids'])

    w_bytes = index['counts'].nbytes + index_sums.nbytes + index['ids'].nbytes + index['samples'].nbytes
    b_bytes = index_bits.nbytes + index_sizes.nbytes + index['ids'].nbytes + index['samples'].nbytes

    rows = []
    references = {}
    for method, search, build_s, config, size in [
            ('exact_weighted', weighted, w_build, 'block_size=16384', w_bytes),
            ('exact_binary', binary, b_build, 'bitset', b_bytes)]:
        res = run_queries(search, queries['ids'])
        check_results(res)
        references[method] = res
        peak = peak_memory(search, min(20, len(Q)))

        agree = None
        if index['regions'] is not None:
            agree = region_agreement(res, queries['regions'], index)

        row = dict(common)
        row.update({'method': method, 'config': config, 'reference': method,
                    'build_s': build_s, 'index_bytes': size, 'peak_query_bytes': peak})
        row.update(summarize(evaluate(res, res), res, n_index, agree))
        rows.append(row)

    # this file is the answer key everyone else checks against
    save_results(OUT_FOLDER + '/reference/' + name + '_' + split_name + '.csv', references)

    # binary graded against the weighted answer key
    b_res = references['exact_binary']
    exact_w = exact_scores_for(b_res, Q, index, 'weighted')
    row = dict(common)
    row.update({'method': 'exact_binary', 'config': 'bitset', 'reference': 'exact_weighted'})
    row.update(summarize(evaluate(references['exact_weighted'], b_res, exact_w), b_res, n_index))
    rows.append(row)
    return rows


# make a split.json for every dataset
def make_splits():
    # 6. Make the datasets and their splits
    # One `split.json` per dataset folder. A noisy copy (`_noise5` etc.) has the same cells and IDs as its clean dataset, so it gets the clean dataset's split copied over. That way a query is the same cell at every noise level.
    # one split per clean dataset, noisy copies reuse the clean split so the queries are the same cells
    for name in list_datasets(DATA_FOLDER):
        data_dir = DATA_FOLDER + '/' + name
        seed, noise = seed_and_noise(name)
        if os.path.exists(data_dir + '/split.json'):
            print('already split', name)
            continue

        if noise != '0':
            clean_dir = DATA_FOLDER + '/' + name.split('_noise')[0]
            clean_ids = np.load(clean_dir + '/ids.npy')
            if not np.array_equal(clean_ids, np.load(data_dir + '/ids.npy')):
                print('ERROR:', name, 'does not have the same IDs as', clean_dir)
            f = open(data_dir + '/split.json', 'x')
            json.dump(load_split(clean_dir), f, indent=1)
            f.close()
            print('copied the clean split into', name)
            continue

        make_split(data_dir, int(seed), N_QUERIES, n_val_samples=N_QUERY_SAMPLES, n_test_samples=N_QUERY_SAMPLES)
        print('made split for', name)


# exact searches on every dataset plus the summary file
def run_exact():
    # 15. Run everything
    # Runs every dataset folder in `DATA_FOLDER`. Saves `summary_<split>.csv` (one row per dataset and method) and `environment.json` (which machine and versions, since timings depend on the machine).
    os.makedirs(OUT_FOLDER, exist_ok=True)
    # save which machine this ran on, since timings depend on it
    env = {'platform': platform.platform(), 'machine': platform.machine(),
           'processor': platform.processor(), 'cpu_count': os.cpu_count(),
           'python': platform.python_version(), 'numpy': np.__version__,
           'utc_time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    f = open(OUT_FOLDER + '/environment.json', 'w')
    json.dump(env, f, indent=2)
    f.close()

    # run every dataset and save the summary after each one
    summary_rows = []
    for name in list_datasets(DATA_FOLDER):
        new_rows = benchmark_dataset(DATA_FOLDER + '/' + name, SPLIT)
        summary_rows.extend(new_rows)
        for r in new_rows:
            if r['reference'] == r['method']:
                print(f"{r['dataset']:22s} N={r['n_index']:<7d} {r['method']:15s} "
                      f"median {r['query_ms_median']:.3f} ms  p95 {r['query_ms_p95']:.3f} ms")
        write_summary(OUT_FOLDER + '/summary_' + SPLIT + '.csv', summary_rows)
    print('wrote', OUT_FOLDER + '/summary_' + SPLIT + '.csv')

    # Accuracy check
    # Each method against itself should be recall 1.0 and loss 0. Binary against weighted shows how much the binary version misses.
    # each method against itself should be perfect, binary vs weighted shows what binary misses
    for r in summary_rows:
        print(f"{r['dataset']:22s} {r['method']:15s} vs {r['reference']:15s} "
              f"recall_id={r['recall_id_mean']:.3f}  recall_score={r['recall_score_mean']:.3f}  "
              f"loss={r['score_loss_mean']:.3f}")


# put everyone's summary files into one table and make the plots
def team_table():
    # 16. Team results table and plots
    # Reads the summary file from each person's results folder (whatever exists so far), puts them in one table `results/<source>/team_summary_<split>.csv`, and plots every method together. Rerun this after Shaker and Sai have run theirs.
    #
    # The size plots use clean datasets only. Each point is the mean over the seeds; the bar spans the lowest and highest seed. The noise plot uses the 10,000 datasets. For Shaker's scans only `MINHASH_K` is plotted, but every K is in the table.
    import matplotlib.pyplot as plt

    NAMES = {'exact_weighted': 'Exact weighted Jaccard scan',
             'exact_binary': 'Exact binary bitset scan',
             'wmh_scan': 'Weighted MinHash signature scan',
             'lsh_rerank': 'LSH + exact rerank',
             'binary_minhash': 'Binary MinHash scan'}

    # read whatever summary files exist so far
    team_rows = []
    for person_folder in ['exact', 'minhash', 'lsh']:
        path = RESULTS + '/' + person_folder + '/summary_' + SPLIT + '.csv'
        if not os.path.exists(path):
            print('not there yet:', path)
            continue
        f = open(path, 'r', newline='')
        for row in csv.DictReader(f):
            team_rows.append(row)
        f.close()
    write_summary(RESULTS + '/team_summary_' + SPLIT + '.csv', team_rows)
    print(len(team_rows), 'rows in', RESULTS + '/team_summary_' + SPLIT + '.csv')

    # which K to show in the plots for the signature scans
    MINHASH_K = 64      # Shaker tries K = 32, 64, 128. Only this one goes in the plots (see his chosen_K.json)

    # group values by (method, size), only clean rows that timed their own method
    # group the numbers by method and index size, clean data only
    METRICS = ['query_ms_median', 'query_ms_p95', 'index_bytes', 'build_s', 'recall_score_mean']
    groups = {}
    for r in team_rows:
        if r['build_s'] == '' or r['noise_pct'] != '0':      # cross-check rows have no timing of their own
            continue
        if r['method'] in ['wmh_scan', 'binary_minhash'] and not r['config'].startswith('K=' + str(MINHASH_K) + ','):
            continue
        key = (r['method'], int(r['n_index']))
        if key not in groups:
            groups[key] = {}
            for m in METRICS:
                groups[key][m] = []
        for m in METRICS:
            groups[key][m].append(float(r[m]))

    # numbers behind the figures
    # save the numbers behind the plots
    f = open(RESULTS + '/by_size_' + SPLIT + '.csv', 'w', newline='')
    writer = csv.writer(f)
    writer.writerow(['method', 'n_index', 'n_seeds', 'metric', 'mean', 'min', 'max'])
    for key in sorted(groups):
        for m in groups[key]:
            v = groups[key][m]
            writer.writerow([key[0], key[1], len(v), m, sum(v) / len(v), min(v), max(v)])
    f.close()

    # one line per method vs index size, bars go from the lowest to the highest seed
    def plot_metric(metric, ylabel, title, filename, log_y=True):
        plt.figure(figsize=(6, 4))
        methods = []
        for key in sorted(groups):
            if key[0] not in methods:
                methods.append(key[0])
        for method in methods:
            sizes = []
            means = []
            low = []
            high = []
            for key in sorted(groups):
                if key[0] != method:
                    continue
                v = groups[key][metric]
                mean = sum(v) / len(v)
                sizes.append(key[1])
                means.append(mean)
                low.append(mean - min(v))
                high.append(max(v) - mean)
            plt.errorbar(sizes, means, yerr=[low, high], marker='o', capsize=3,
                         label=NAMES.get(method, method))
        plt.xscale('log')
        if log_y:
            plt.yscale('log')
        plt.xlabel('profiles in the index')
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS + '/' + filename, dpi=150)
        plt.show()

    # the four size plots
    plot_metric('query_ms_median', 'median query time (ms)', 'Query time', 'query_time_vs_size.png')
    plot_metric('index_bytes', 'index size (bytes)', 'Memory', 'memory_vs_size.png')
    plot_metric('build_s', 'build time (s)', 'Build time', 'build_time_vs_size.png')
    plot_metric('recall_score_mean', 'recall@10 (by score)', 'Accuracy', 'recall_vs_size.png', log_y=False)

    # recall vs label noise, n = 10000 only
    noise_points = {}
    for r in team_rows:
        if r['build_s'] == '' or not r['dataset'].startswith('n10000_'):
            continue
        if r['method'] in ['wmh_scan', 'binary_minhash'] and not r['config'].startswith('K=' + str(MINHASH_K) + ','):
            continue
        key = (r['method'], int(r['noise_pct']))
        if key not in noise_points:
            noise_points[key] = []
        noise_points[key].append(float(r['recall_score_mean']))

    if len(set(k[1] for k in noise_points)) > 1:
        plt.figure(figsize=(6, 4))
        methods = sorted(set(k[0] for k in noise_points))
        for method in methods:
            x = []
            y = []
            for key in sorted(noise_points):
                if key[0] == method:
                    x.append(key[1])
                    y.append(sum(noise_points[key]) / len(noise_points[key]))
            plt.plot(x, y, 'o-', label=NAMES.get(method, method))
        plt.xlabel('cell labels replaced (%)')
        plt.ylabel('recall@10 (by score)')
        plt.title('Recall vs label noise, n = 10000')
        plt.ylim(0, 1.02)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(RESULTS + '/recall_vs_noise.png', dpi=150)
        plt.show()
    else:
        print('no noisy datasets yet, skipping the noise plot')
