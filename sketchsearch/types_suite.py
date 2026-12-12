"""Shaker's part: every method on the data with 10, 50 and 200 cell types (Section 4.2).
run(split) runs the whole study in order; main() runs one group."""

# How it works
# Run from the top folder of the repository (python -m sketchsearch.types_suite ...):
#     --split val --group 10K        the nine 10K datasets (T = 10, 50, 200), then the
#                                    fallback at 10K
#     --split val --group T10_100K   the three T = 10 100K datasets
#     --split val --group T50_100K   the three T = 50 100K datasets, then the fallback
#     --split val --group T200_100K  the three T = 200 100K datasets, then the fallback
#     --split val --combine          writes summary_val.csv, costs_val.csv,
#                                    calibration_lsh_100k.csv, environment_val.json and
#                                    results/synthetic_types/chosen_settings_types.json
#     --split test                   the test split of the T = 50 and 200 datasets
# Add --console-log PATH to copy everything printed into PATH (refused if PATH exists).
# The 100K groups refuse to start before all 10K work and the lean path proof
# (sketchsearch/types_lean_check.py) are done. A dataset already done is not run again.
#
# How it runs:
#   - One dataset per process: that process times and grades every method (the
#     shared cost rule, the same code as costs.py), and also measures build memory
#     with tracemalloc where the run stays under 1.2 GB (all 10K rows, non-LSH rows
#     at 100K). Then one fresh process per method measures build memory with the
#     operating system's own private memory counters, minus a baseline taken after
#     the imports and before loading data. That is the memory reported.
#   - Every process is watched and stopped if it passes 1.2 GB.
#   - Data is read with the lean path: lean_load (uint8 counts), the team apply_split,
#     and the float64 profiles only while a method needs them.
#
# Outputs, in results/synthetic_types/final/:
#   parts/<dataset>_<split>_<tag>.json    rows and costs of one process (tag main or fallback_...)
#   parts/memory/<dataset>_<split>_<method>_<config>.json   one memory process
#   parts/fallback_T<T>_<size>.json         what the fallback did for one T and size
#   per_query/<dataset>_<split>_<tag>.csv per-query IDs, scores and candidate counts
#   banding/<dataset>_<split>_<config>.json   graded LSH banding settings (fallback only)
#   kdtree_stop.csv, skipped.csv          where the k-d tree was stopped, and runs over 1.2 GB
#   summary_<split>.csv (SUMMARY_COLUMNS), costs_<split>.csv, environment_<split>.json
#   calibration_lsh_100k.csv              process counters against main-study tracemalloc (T = 10, 100K)

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import threading
import time
import tracemalloc

import numpy as np
from scipy import sparse  # noqa: F401  (loaded before the memory baseline, like every other library)

from . import costs as main_costs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # the folder that holds sketchsearch/
from .banding import SETTINGS as BAND_SETTINGS, CURRENT as BAND_CURRENT, choose as banding_choose
from .shared_any import (DATA_FOLDER, N_NEIGHBORS, PROJECT, SUMMARY_COLUMNS, TOP, apply_split,
                    check_results, evaluate, exact_scores_for, load_results, load_split,
                    peak_memory, region_agreement, run_queries, save_results, seed_and_noise,
                    summarize, write_summary)
from .comparison import FAISS_NPROBE, HAVE_FAISS, build_kdtree, faiss_candidates, kdtree_candidates, rerank
from .hexagon import build_faiss, faiss_bytes
from .lean_load import lean_load
from .lsh import build_index, index_size, lsh_search
from .minhash_any import hash_for, weighted_minhash
from .sparse_exact import expand, sparse_search
from .sparse_exact import index_bytes as sparse_bytes
from .settings import read_json

DATA_SOURCE = 'synthetic_types'
TYPES_RESULTS = PROJECT + '/results/synthetic_types'
OUT = TYPES_RESULTS + '/final'
PARTS = OUT + '/parts'
MEMORY_PARTS = PARTS + '/memory'
PER_QUERY = OUT + '/per_query'
BANDING = OUT + '/banding'
CHOSEN_TYPES_PATH = TYPES_RESULTS + '/chosen_settings_types.json'
CHOSEN_TYPES_REL = 'results/synthetic_types/chosen_settings_types.json'    # path as git knows it
STEP5_SUMMARY = PROJECT + '/results/synthetic/final/summary_val.csv'
STEP5_COSTS = PROJECT + '/results/synthetic/final/costs_val.csv'
VAL_REFERENCE = PROJECT + '/results/synthetic/exact/reference'
LEAN_PROOF = OUT + '/lean_path_check.txt'
LEAN_PROOF_LINE = 'LEAN PATH IDENTICAL'

MEMORY_LIMIT_BYTES = 1.2e9    # the laptop has about 1.6 GB free
# test split only: every process of a T = 200 100K test dataset (timing and memory) may
# use up to 1.4 GB
TEST_T200_100K_LIMIT_BYTES = 1.4e9
POLL_S = 0.2
PASS = 0.90                   # the target: mean val recall_score over the 3 seeds
KD_STOP_RATIO = 10.0          # stop the k-d tree for a T when it is 10 times slower than dense exact
SIZES = [10000, 100000]
TYPE_COUNTS = [10, 50, 200]
SEEDS = [0, 1, 2]
K_LADDER = [32, 64, 128]
ONE_THREAD = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}

# the methods, in the order they run (the exact answer keys first)
METHOD_ORDER = ['exact_weighted', 'sparse_exact', 'exact_binary', 'faiss_ivf_rerank', 'kdtree_rerank',
                'wmh_scan', 'binary_minhash', 'lsh_rerank']
FIXED = [('exact_weighted', 'block_size=16384'), ('sparse_exact', 'levels=25'), ('exact_binary', 'bitset'),
         ('faiss_ivf_rerank', 'nprobe=8,candidates=50'), ('kdtree_rerank', 'candidates=50')]
SKETCHES = ['wmh_scan', 'binary_minhash', 'lsh_rerank']
# the chosen sketch settings; checked against
# results/synthetic/chosen_settings.json at start-up
EXPECTED_SKETCHES = {'n10000': [('wmh_scan', 'K=64,seed=42'), ('binary_minhash', 'K=32,seed=42'),
                            ('lsh_rerank', 'K=64,b=8,r=8')],
                 'n100000': [('wmh_scan', 'K=64,seed=42'), ('binary_minhash', 'K=32,seed=42'),
                             ('lsh_rerank', 'K=64,b=8,r=8'), ('lsh_rerank', 'K=128,b=8,r=16')]}
REFERENCE_OF = dict(main_costs.REFERENCE_OF, sparse_exact='exact_weighted', faiss_ivf_rerank='exact_weighted',
                    kdtree_rerank='exact_weighted')
# what a query needs, per method (index_bytes counts the same parts). The parts
# made by the build are in the built dict; 'counts' and 'ids' come from the index.
QUERY_NEEDS = {'exact_weighted': ['counts', 'sums', 'ids'],
               'sparse_exact': ['X', 'ids'],
               'exact_binary': ['bits', 'sizes', 'ids'],
               'faiss_ivf_rerank': ['ivf', 'quantizer', 'counts', 'sums', 'ids'],
               'kdtree_rerank': ['tree', 'counts', 'sums', 'ids'],
               'wmh_scan': ['sigs', 'ids'],
               'binary_minhash': ['sigs', 'ids'],
               'lsh_rerank': ['buckets', 'counts', 'sums', 'ids']}
NOT_HELD = {'lsh_rerank': ['sigs']}       # given back by the build only for the signature check
NEEDS_PROFILES = ['faiss_ivf_rerank', 'kdtree_rerank', 'wmh_scan', 'binary_minhash', 'lsh_rerank']
CHECK_COLUMNS = main_costs.CHECK_COLUMNS
STEP5_SAME_COLUMNS = CHECK_COLUMNS + ['index_bytes', 'n_returned_mean', 'missing_total', 'queries_with_missing']
TOLERANCE = main_costs.TOLERANCE
COST_COLUMNS = ['dataset', 'method', 'config', 'n_types', 'n_index', 'sign_s', 'structure_s', 'build_s',
                'index_bytes', 'os_build_peak_bytes', 'os_resident_bytes', 'os_baseline_bytes', 'os_counter',
                'query_sign_ms_median', 'batch_sign_ms_per_profile', 'region_agreement_by10',
                'tm_build_peak_bytes', 'tm_resident_bytes', 'tm_resident_total_bytes', 'memory_note']
KD_COLUMNS = ['n_types', 'dataset', 'kdtree_ms_median', 'dense_ms_median', 'ratio', 'stopped_for_T']
SKIP_COLUMNS = ['dataset', 'n_types', 'n_index', 'what', 'status', 'peak_one_process_bytes', 'wall_s']


# 1. Datasets

# all 18 datasets, in run order: 10K first, then 100K; T = 10, 50, 200; seeds 0, 1, 2
def dataset_list():
    out = []
    for size in SIZES:
        for n_types in TYPE_COUNTS:
            for seed in SEEDS:
                if n_types == 10:
                    name = 'n' + str(size) + '_seed' + str(seed)     # the team data, where it is now
                    folder = DATA_FOLDER + '/' + name
                else:
                    name = 'T' + str(n_types) + '_n' + str(size) + '_s' + str(seed)
                    folder = DATA_FOLDER + '/synthetic_types/' + name
                out.append({'name': name, 'dir': folder, 'T': n_types, 'size': size, 'seed': seed})
    return out


DATASETS = dataset_list()
BY_NAME = {d['name']: d for d in DATASETS}
GROUPS = {'10K': [d for d in DATASETS if d['size'] == 10000],
          'T10_100K': [d for d in DATASETS if d['size'] == 100000 and d['T'] == 10],
          'T50_100K': [d for d in DATASETS if d['size'] == 100000 and d['T'] == 50],
          'T200_100K': [d for d in DATASETS if d['size'] == 100000 and d['T'] == 200]}
TEST_DATASETS = [d for d in DATASETS if d['T'] != 10]     # see test_refusal_reasons


# n10000 or n100000
def size_key(size):
    return 'n' + str(size)


# the seed and noise level of a dataset name
def seed_noise(name):
    if name.startswith('T'):
        return name.rsplit('_s', 1)[1], '0'
    return seed_and_noise(name)


# the datasets with T cell types and this size
def group_datasets(n_types, size):
    return [d for d in DATASETS if d['T'] == n_types and d['size'] == size]


# 2. The lean path

# lean_load keeps the counts as uint8 and never builds the float64 table; after
# the team's apply_split the full table and the other splits are dropped, so the
# only counts left are the index rows and the query rows
def load_lean(data_dir, split):
    data = lean_load(data_dir, with_counts=True)
    n_types = data['n_types']
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts[split]
    data = None
    parts = None
    return index, queries, n_types


# the float64 profiles, counts / 25, made only while a method needs them
def make_profiles(counts):
    return counts / N_NEIGHBORS


# 3. Building, index size and search

# gives back (what the search needs, sign_s, structure_s). The five main-study methods
# are built as in main_costs.build. profiles=None makes the profiles here, outside
# the timing, and lets them go as soon as the method no longer needs them.
def build_types(method, config, index, profiles=None):
    if method in ['exact_weighted', 'exact_binary']:
        return main_costs.build(method, config, index, None)

    if method in ['wmh_scan', 'binary_minhash']:
        if profiles is None:
            return main_costs.build(method, config, index, make_profiles(index['counts']))
        return main_costs.build(method, config, index, profiles)

    if method == 'lsh_rerank':
        # the same steps as main_costs.build, but the profiles are dropped after signing
        p = main_costs.parse_config(config)
        if profiles is None:
            profiles = make_profiles(index['counts'])
        hash_params = hash_for(profiles.shape[1])
        start = time.perf_counter()
        sigs = weighted_minhash(profiles, hash_params, p['K'])
        sign_s = time.perf_counter() - start
        profiles = None
        start = time.perf_counter()
        buckets_list = build_index(sigs.tolist(), p['b'], p['r'])
        sums = index['counts'].sum(axis=1, dtype=np.float64)
        structure_s = time.perf_counter() - start
        return {'buckets': buckets_list, 'sums': sums, 'sigs': sigs}, sign_s, structure_s

    if method == 'sparse_exact':
        start = time.perf_counter()
        X = expand(index['counts'])
        return {'X': X}, 0.0, time.perf_counter() - start

    if method in ['faiss_ivf_rerank', 'kdtree_rerank']:
        if profiles is None:
            profiles = make_profiles(index['counts'])      # made outside the timing, as in the notebook
        start = time.perf_counter()
        if method == 'faiss_ivf_rerank':
            built = build_faiss(profiles, FAISS_NPROBE)
        else:
            tree, tree_bytes = build_kdtree(profiles)
            built = {'tree': tree, 'tree_bytes': tree_bytes}
        built['sums'] = index['counts'].sum(axis=1, dtype=np.float64)   # the re-scoring needs row sums
        return built, 0.0, time.perf_counter() - start

    raise ValueError('unknown method ' + method)


# everything the method needs to answer a query; no sample labels (shared cost rule)
def index_bytes_types(method, config, built, index):
    rescore = index['counts'].nbytes + built['sums'].nbytes + index['ids'].nbytes if 'sums' in built else 0
    if method == 'sparse_exact':
        return sparse_bytes(built['X'], index['ids'])
    if method == 'faiss_ivf_rerank':
        return faiss_bytes(built) + rescore
    if method == 'kdtree_rerank':
        return built['tree_bytes'] + rescore
    return main_costs.index_bytes_of(method, config, built, index)


# the search function of one method, for one query (any T)
def make_search_types(method, config, built, index, queries, file_sigs):
    if method == 'sparse_exact':
        def search(i):
            return sparse_search(built['X'], queries['counts'][i], index['ids'])
        return search
    if method in ['faiss_ivf_rerank', 'kdtree_rerank']:
        q_profiles = make_profiles(queries['counts'])
        find = faiss_candidates if method == 'faiss_ivf_rerank' else kdtree_candidates
        thing = built if method == 'faiss_ivf_rerank' else built['tree']

        def search(i):
            return rerank(find(thing, q_profiles[i]), queries['counts'][i], index, built['sums'])
        return search
    return main_costs.make_search(method, config, built, index, queries, file_sigs)


# the saved signatures, read from disk only when needed (memory map)
def signature_file(data_dir, method, config):
    if method not in SKETCHES:
        return None
    K = str(main_costs.parse_config(config)['K'])
    prefix = '/binary_signatures_K' if method == 'binary_minhash' else '/signatures_K'
    return np.load(data_dir + prefix + K + '.npy', mmap_mode='r')


# fresh signatures against the saved file, a block of rows at a time
def same_as_saved(sigs, file_sigs, rows, block=8192):
    for start in range(0, len(rows), block):
        if not np.array_equal(sigs[start:start + block], file_sigs[rows[start:start + block]]):
            return False
    return True


# 4. Memory: tracemalloc (main-study way) and the operating system's counters

# the main-study measurement (main_costs.measure_build_memory) for any method: the
# profiles are made before the measured window, as in the main study
def measure_tracemalloc(method, config, index, profiles, tries=3):
    for attempt in range(tries):
        gc.collect()
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            held, _, _ = build_types(method, config, index, profiles)
            peak = tracemalloc.get_traced_memory()[1]
            for part in NOT_HELD.get(method, []):
                del held[part]
            gc.collect()
            after = tracemalloc.get_traced_memory()[0]
            parts = list(held.keys())
            # arrays a query needs that were made before the window: counts and ids
            # from the index, and for the k-d tree the profiles it keeps
            added = [index[p].nbytes for p in QUERY_NEEDS[method] if p in ['counts', 'ids']]
            if method == 'kdtree_rerank' and np.shares_memory(np.asarray(held['tree'].get_arrays()[0]), profiles):
                added.append(profiles.nbytes)
            held = None
            return max(peak - before, 0), max(after - before, 0), max(after - before, 0) + sum(added), parts
        except MemoryError:
            held = None
            print('    out of memory while measuring', method, config, '- try', attempt + 1, 'of', tries)
        finally:
            tracemalloc.stop()
            gc.collect()
    raise SystemExit('Stopping: out of memory while measuring the build of ' + method + ' ' + config)


# the operating system's own memory numbers for this process (not sampled readings)
def os_counters():
    import psutil
    info = psutil.Process().memory_info()
    if sys.platform == 'win32':
        return {'counter': 'windows PrivateUsage / PeakPagefileUsage', 'private': info.private,
                'peak_private': info.peak_pagefile, 'wset': info.wset, 'peak_wset': info.peak_wset}
    if sys.platform.startswith('linux'):
        status = {}
        for line in open('/proc/self/status'):
            key, _, value = line.partition(':')
            if key in ['VmRSS', 'VmHWM']:
                status[key] = int(value.split()[0]) * 1024
        return {'counter': 'linux VmRSS / VmHWM (resident, not private)', 'private': status['VmRSS'],
                'peak_private': status['VmHWM'], 'wset': status['VmRSS'], 'peak_wset': status['VmHWM']}
    raise SystemExit('The memory processes read Windows or Linux counters; this system is ' + sys.platform)


# 5. Child process 1: one dataset, timed and graded

# where the per-query results of one run go
def per_query_path(name, split, tag):
    return PER_QUERY + '/' + name + '_' + split + '_' + tag + '.csv'


# where the rows of one run go
def part_path(name, split, tag):
    return PARTS + '/' + name + '_' + split + '_' + tag + '.json'


# the key of one method and setting in the per-query file
def result_key(method, full_config):
    return method + '|' + full_config


# the exact answer keys saved by the main run of a dataset
def answer_keys_from_main(name, split):
    path = per_query_path(name, split, 'main')
    return {'exact_weighted': load_results(path, result_key('exact_weighted', 'block_size=16384,fixed')),
            'exact_binary': load_results(path, result_key('exact_binary', 'bitset,fixed'))}


# every method on one dataset (runs in its own process)
def child_dataset(name, split, tag, jobs, tm_rows):
    ds = BY_NAME[name]
    index, queries, n_types = load_lean(ds['dir'], split)
    if n_types != ds['T']:
        raise SystemExit('STOP: ' + name + ' has ' + str(n_types) + ' types, expected ' + str(ds['T']))
    n_index = len(index['ids'])
    seed, noise = seed_noise(name)
    q_profiles = make_profiles(queries['counts'])
    refs = {} if tag == 'main' else answer_keys_from_main(name, split)
    rows, costs, per_query = [], [], {}
    print(f'[{name}] {tag}: {len(jobs)} rows, {n_index} in the index, {len(queries["ids"])} {split} queries, '
          f'T = {n_types}', flush=True)

    # pass 1: timed build, timed queries, grading (the shared cost rule, as in main_costs.run_dataset)
    for method, config, label in jobs:
        start_row = time.perf_counter()
        file_sigs = signature_file(ds['dir'], method, config)
        built, sign_s, structure_s = build_types(method, config, index)
        if file_sigs is not None and not same_as_saved(built['sigs'], file_sigs, index['rows']):
            raise SystemExit('STOP: fresh ' + method + ' ' + config + ' signatures differ from the saved file for ' +
                             name)
        for part in NOT_HELD.get(method, []):
            del built[part]                                   # the search does not use them
        ib = index_bytes_types(method, config, built, index)
        search = make_search_types(method, config, built, index, queries, file_sigs)
        res = run_queries(search, queries['ids'])
        check_results(res)
        peak_q = peak_memory(search, min(20, len(queries['ids'])))
        saved_q_sigs = None if file_sigs is None else np.asarray(file_sigs[queries['rows']])
        sign_ms = 0.0
        if method in SKETCHES:
            sign_ms = main_costs.query_sign_ms_median(method, config, q_profiles, saved_q_sigs, name)

        if method in ['exact_weighted', 'exact_binary'] and tag == 'main':
            refs[method] = res                                # the timed exact run is the answer key
        ref = refs[REFERENCE_OF[method]]
        if method in ['wmh_scan', 'binary_minhash']:
            kind = 'weighted' if method == 'wmh_scan' else 'binary'
            graded = evaluate(ref, res, exact_scores_for(res, queries['counts'], index, kind))
        else:
            graded = evaluate(ref, res)                       # these scores are already exact
        agree = region_agreement(res, queries['regions'], index)
        by10 = main_costs.region_agreement_by10(res, queries['regions'], index)

        full_config = config + ',' + label
        row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': split, 'n_index': n_index,
               'n_features': n_types, 'seed': seed, 'noise_pct': noise, 'k': TOP, 'method': method,
               'config': full_config, 'reference': REFERENCE_OF[method], 'build_s': sign_s + structure_s,
               'index_bytes': ib, 'peak_query_bytes': peak_q}
        row.update(summarize(graded, res, n_index, agree))
        rows.append(row)
        costs.append({'dataset': name, 'method': method, 'config': full_config, 'n_types': n_types,
                      'n_index': n_index, 'sign_s': sign_s, 'structure_s': structure_s,
                      'build_s': sign_s + structure_s, 'index_bytes': ib, 'query_sign_ms_median': sign_ms,
                      'batch_sign_ms_per_profile': sign_s * 1000 / n_index, 'region_agreement_by10': by10,
                      'memory_note': ''})
        per_query[result_key(method, full_config)] = res
        print(f'[{name}]   {method:16s} {full_config:26s} recall_score {row["recall_score_mean"]:.4f}  '
              f'query ms {row["query_ms_median"]:9.3f}  build s {row["build_s"]:7.2f}  '
              f'({time.perf_counter() - start_row:.0f} s)', flush=True)
        built = None
        search = None
        file_sigs = None
        gc.collect()

    # pass 2: tracemalloc, the main-study way, only where the run stays under 1.2 GB
    for (method, config, label), cost in zip(jobs, costs):
        if not tm_rows[method + '|' + config]:
            cost['memory_note'] = 'no tracemalloc pass (LSH at 100K goes over 1.2 GB with it)'
            continue
        profiles = make_profiles(index['counts']) if method in NEEDS_PROFILES else None
        peak, resident, total, _ = measure_tracemalloc(method, config, index, profiles)
        profiles = None
        cost['tm_build_peak_bytes'] = peak
        cost['tm_resident_bytes'] = resident
        cost['tm_resident_total_bytes'] = total
        if method == 'faiss_ivf_rerank':
            cost['memory_note'] = 'tracemalloc does not see the FAISS C++ memory'

    checks = self_checks_dataset(name, n_types, rows, per_query, split, tag)
    os.makedirs(PARTS, exist_ok=True)
    save_results(per_query_path(name, split, tag), per_query)
    f = open(part_path(name, split, tag), 'w')
    json.dump({'dataset': name, 'split': split, 'tag': tag, 'jobs': jobs, 'rows': rows, 'costs': costs,
               'checks': checks}, f, indent=1)
    f.close()
    print(f'[{name}] {tag} done: checks passed ({"; ".join(checks)})', flush=True)


# stops the run if any check fails; gives back what was checked
def self_checks_dataset(name, n_types, rows, per_query, split, tag):
    done = []
    keys = list(per_query.keys())
    dense_key = result_key('exact_weighted', 'block_size=16384,fixed')
    sparse_key = result_key('sparse_exact', 'levels=25,fixed')
    if dense_key in per_query and sparse_key in per_query:
        for d, s in zip(per_query[dense_key], per_query[sparse_key]):
            if d['result_ids'] != s['result_ids'] or d['scores'] != s['scores']:
                raise SystemExit('STOP: sparse exact differs from dense exact on ' + name + ' query ' +
                                 str(d['query_id']))
        done.append('sparse = dense on every query')
    for row in rows:
        if row['method'] in ['exact_weighted', 'exact_binary', 'sparse_exact']:
            for col in ['recall_id_mean', 'recall_score_mean']:
                if abs(float(row[col]) - 1.0) > TOLERANCE:
                    raise SystemExit('STOP: ' + name + ' ' + row['method'] + ' ' + col + ' = ' + repr(row[col]))
    if n_types == 10 and split == 'val':
        # the timed exact runs must give the saved val answer keys
        path = VAL_REFERENCE + '/' + name + '_val.csv'
        for method, key in [('exact_weighted', dense_key), ('exact_binary', result_key('exact_binary', 'bitset,fixed'))]:
            if key not in per_query:
                continue
            saved = load_results(path, method)
            for a, b in zip(saved, per_query[key]):
                if (a['query_id'], a['result_ids'], a['scores'], a['n_candidates']) != \
                        (b['query_id'], b['result_ids'], b['scores'], b['n_candidates']):
                    raise SystemExit('STOP: ' + name + ' ' + method + ' differs from the saved answer key ' + path)
            if len(saved) != len(per_query[key]):
                raise SystemExit('STOP: ' + name + ' answer key has a different number of queries')
        done.append('exact = saved val answer keys')
        # the five main-study methods must give the main-study numbers that are not measured
        step5 = {}
        f = open(STEP5_SUMMARY, 'r', newline='')
        for r in csv.DictReader(f):
            if r['dataset'] == name:
                step5[(r['method'], main_costs.strip_label(r['config']))] = r
        f.close()
        n_compared = 0
        for row in rows:
            key = (row['method'], main_costs.strip_label(row['config']))
            if row['method'] not in main_costs.METHOD_ORDER:
                continue
            if key not in step5:
                raise SystemExit('STOP: no main-study row for ' + name + ' ' + str(key))
            for col in STEP5_SAME_COLUMNS:
                if abs(float(row[col]) - float(step5[key][col])) > TOLERANCE:
                    raise SystemExit('STOP: ' + name + ' ' + str(key) + ' ' + col + ': got ' + repr(row[col]) +
                                     ', main study ' + step5[key][col])
            n_compared += 1
        if n_compared:
            done.append(f'{n_compared} main-study rows reproduced')
    done.append(f'{len(keys)} result lists checked')
    return done


# 6. Child process 2: one method's build memory, operating system counters

# the memory of one method on one dataset (runs in its own process)
def child_memory(name, split, method, config):
    gc.collect()
    base = os_counters()                      # after the imports, before any data
    ds = BY_NAME[name]
    index, queries, n_types = load_lean(ds['dir'], split)
    queries = None
    built, _, _ = build_types(method, config, index)
    ib = index_bytes_types(method, config, built, index)
    for part in NOT_HELD.get(method, []):
        del built[part]
    # keep only what a query needs: the built parts, and counts and ids if needed
    for key in list(index.keys()):
        if key not in QUERY_NEEDS[method]:
            del index[key]
    gc.collect()
    after = os_counters()
    out = {'dataset': name, 'method': method, 'config': config, 'index_bytes': ib, 'counter': base['counter'],
           'baseline_private': base['private'], 'baseline_peak_private': base['peak_private'],
           'after_private': after['private'], 'peak_private': after['peak_private'],
           'os_build_peak_bytes': after['peak_private'] - base['private'],
           'os_resident_bytes': after['private'] - base['private'],
           'peak_at_imports': after['peak_private'] <= base['peak_private'],
           'peak_wset': after['peak_wset'], 'kept': sorted(list(built.keys()) + list(index.keys()))}
    print('RESULT ' + json.dumps(out), flush=True)


# 7. Child process 3: one LSH banding setting, graded only (fallback)

# one LSH setting on one dataset, graded only (runs in its own process)
def child_band(name, split, K, r):
    b = K // r
    ds = BY_NAME[name]
    index, queries, n_types = load_lean(ds['dir'], split)
    ref = answer_keys_from_main(name, split)['exact_weighted']
    sums = index['counts'].sum(axis=1, dtype=np.float64)
    n_idx = len(index['ids'])
    # Python lists of signatures, the same lists as banding.signatures_for
    file_sigs = np.load(ds['dir'] + '/signatures_K' + str(K) + '.npy', mmap_mode='r')
    picked = np.asarray(file_sigs[index['rows']])
    i_sigs = picked.tolist()
    picked = None
    q_sigs = np.asarray(file_sigs[queries['rows']]).tolist()
    file_sigs = None
    start = time.perf_counter()
    buckets_list = build_index(i_sigs, b, r)
    build_s = time.perf_counter() - start
    i_sigs = None

    def search(i):
        return lsh_search(buckets_list, q_sigs[i], queries['counts'][i], b, r, index, sums)

    res = run_queries(search, queries['ids'])
    check_results(res)
    seed, noise = seed_noise(name)
    row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': split, 'n_index': n_idx, 'n_features': n_types,
           'seed': seed, 'noise_pct': noise, 'k': TOP, 'method': 'lsh_rerank',
           'config': 'K=' + str(K) + ',b=' + str(b) + ',r=' + str(r), 'reference': 'exact_weighted',
           'build_s': build_s, 'index_bytes': index_size(buckets_list, r, index, sums),
           'peak_query_bytes': peak_memory(search, min(20, len(queries['ids'])))}
    row.update(summarize(evaluate(ref, res), res, n_idx, region_agreement(res, queries['regions'], index)))
    print('RESULT ' + json.dumps(row), flush=True)


# 8. The watcher (parent process)

# the kill limit for every process of one dataset: 1.4 GB for the T = 200 100K
# test datasets, 1.2 GB for everything else
def memory_limit(ds, split):
    if split == 'test' and ds['T'] == 200 and ds['size'] == 100000:
        return TEST_T200_100K_LIMIT_BYTES
    return MEMORY_LIMIT_BYTES


# runs this suite's child in a fresh process with one thread, prints what it
# prints, and stops it if any process of it passes the limit (working set
# high-water mark; 1.2 GB unless the caller gives another limit)
def run_watched(child_args, label, limit=MEMORY_LIMIT_BYTES):
    import psutil
    args = [sys.executable, '-u', '-m', 'sketchsearch.types_suite'] + child_args
    env = dict(os.environ, **ONE_THREAD)
    env['PYTHONPATH'] = REPO + os.pathsep + env.get('PYTHONPATH', '')    # so the child finds the package
    env['SKETCHSEARCH_FOLDER'] = PROJECT      # the full path: the child starts in the project folder
    start = time.perf_counter()
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
                            cwd=PROJECT)
    watched = psutil.Process(proc.pid)
    peak_each = {}
    lines = []
    stopped = ''

    def read_output():
        for line in proc.stdout:
            lines.append(line)
            if not line.startswith('RESULT '):
                print('    ' + line.rstrip(), flush=True)
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    while proc.poll() is None:
        try:
            family = [watched] + watched.children(recursive=True)
        except (psutil.Error, OSError):
            family = [watched]
        for p in family:
            try:
                info = p.memory_info()
                peak_each[p.pid] = max(peak_each.get(p.pid, 0), info.rss, getattr(info, 'peak_wset', 0))
            except (psutil.Error, OSError):
                pass
        if peak_each and max(peak_each.values()) > limit:
            stopped = f'stopped: over {limit / 1e9:.1f} GB after {time.perf_counter() - start:.0f} s'
            for p in reversed(family):
                try:
                    p.kill()
                except psutil.Error:
                    pass
            proc.wait()
            break
        time.sleep(POLL_S)
    reader.join(timeout=30)
    result = None
    for line in lines:
        if line.startswith('RESULT '):
            result = json.loads(line[7:])
    status = stopped or ('ok' if proc.returncode == 0 else 'failed: exit code ' + str(proc.returncode))
    peak = max(peak_each.values()) if peak_each else 0
    print(f'    -> {label}: {status}, {time.perf_counter() - start:.0f} s, peak {peak / 1e6:.0f} MB', flush=True)
    return {'status': status, 'wall_s': time.perf_counter() - start, 'peak_one_process_bytes': peak,
            'result': result, 'tail': ''.join(lines[-15:])}


# add one row to a csv file
def append_csv(path, columns, row):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, 'a', newline='')
    w = csv.DictWriter(f, fieldnames=columns)
    if new:
        w.writeheader()
    w.writerow(row)
    f.close()


# read a csv file into a list of rows (empty if missing)
def read_csv(path):
    if not os.path.exists(path):
        return []
    f = open(path, 'r', newline='')
    rows = list(csv.DictReader(f))
    f.close()
    return rows


# save a json file
def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, 'w')
    json.dump(value, f, indent=1)
    f.close()


# a setting as part of a file name
def slug(config):
    return config.replace('=', '').replace(',', '_')


# where the memory of one method goes
def memory_path(name, split, method, config):
    return MEMORY_PARTS + '/' + name + '_' + split + '_' + method + '_' + slug(config) + '.json'


# datasets skipped for going over the memory limit
def skipped_names(split):
    return {r['dataset'] for r in read_csv(OUT + '/skipped_' + split + '.csv') if r['what'] == 'dataset'}


# the numbers of types where the k-d tree was stopped
def kd_stopped_types():
    return {int(r['n_types']) for r in read_csv(OUT + '/kdtree_stop.csv') if r['stopped_for_T'] == 'yes'}


# tracemalloc where the run stays under 1.2 GB: every 10K row, and non-LSH rows at 100K
def tm_allowed(ds, method):
    return ds['size'] == 10000 or method != 'lsh_rerank'


# one timed process for these rows, then one memory process per row
def run_rows(ds, split, jobs, tag):
    name = ds['name']
    if os.path.exists(part_path(name, split, tag)):
        print(f'  {name} {tag}: already done, not run again')
        return 'done before'
    tm_rows = {m + '|' + c: tm_allowed(ds, m) for m, c, _ in jobs}
    limit = memory_limit(ds, split)               # the same limit for every process of this dataset
    if limit != MEMORY_LIMIT_BYTES:
        print(f'  {name}: memory limit {limit / 1e9:.1f} GB for the timing process and every memory process')
    run = run_watched(['--split', split, '--child-dataset', name, '--tag', tag, '--jobs', json.dumps(jobs),
                       '--tm', json.dumps(tm_rows)], name + ' ' + tag, limit)
    write_json(PARTS + '/' + name + '_' + split + '_' + tag + '_watch.json',
               {k: run[k] for k in ['status', 'wall_s', 'peak_one_process_bytes']} | {'limit_bytes': limit})
    if run['status'].startswith('stopped'):
        append_csv(OUT + '/skipped_' + split + '.csv', SKIP_COLUMNS,
                   {'dataset': name, 'n_types': ds['T'], 'n_index': ds['size'], 'what': 'dataset' if tag == 'main'
                    else tag, 'status': run['status'], 'peak_one_process_bytes': run['peak_one_process_bytes'],
                    'wall_s': round(run['wall_s'], 1)})
        print(f'  {name} {tag}: over {limit / 1e9:.1f} GB, recorded in skipped_{split}.csv and skipped (not retried)')
        return 'skipped'
    if run['status'] != 'ok':
        print(run['tail'])
        raise SystemExit('STOP: the run of ' + name + ' ' + tag + ' failed (' + run['status'] + ')')
    part = read_json(part_path(name, split, tag))
    by_row = {(r['method'], r['config']): r for r in part['rows']}
    for method, config, label in jobs:
        path = memory_path(name, split, method, config)
        if os.path.exists(path):
            continue
        mem = run_watched(['--split', split, '--child-memory', name, method, config],
                          name + ' memory ' + method + ' ' + config, limit)
        record = {'status': mem['status'], 'wall_s': mem['wall_s'],
                  'peak_one_process_bytes': mem['peak_one_process_bytes'], 'result': mem['result'],
                  'limit_bytes': limit}
        if mem['status'].startswith('stopped'):
            # the row keeps its timing and grading; only its memory is missing (not retried)
            append_csv(OUT + '/skipped_' + split + '.csv', SKIP_COLUMNS,
                       {'dataset': name, 'n_types': ds['T'], 'n_index': ds['size'],
                        'what': 'memory ' + method + ' ' + config, 'status': mem['status'],
                        'peak_one_process_bytes': mem['peak_one_process_bytes'], 'wall_s': round(mem['wall_s'], 1)})
        if mem['status'] == 'ok':
            if mem['result']['index_bytes'] != by_row[(method, config + ',' + label)]['index_bytes']:
                raise SystemExit('STOP: the memory process of ' + name + ' ' + method + ' ' + config +
                                 ' built an index of a different size than the timed run')
        elif not mem['status'].startswith('stopped'):
            print(mem['tail'])
            raise SystemExit('STOP: the memory process of ' + name + ' ' + method + ' ' + config + ' failed')
        write_json(path, record)
    return 'ran'


# stop the k-d tree for a T when it is too slow, checked after each dataset
def kd_check(ds, split):
    part = read_json(part_path(ds['name'], split, 'main'))
    ms = {r['method']: float(r['query_ms_median']) for r in part['rows']}
    if 'kdtree_rerank' not in ms:
        return
    ratio = ms['kdtree_rerank'] / ms['exact_weighted']
    stopped = ratio > KD_STOP_RATIO
    append_csv(OUT + '/kdtree_stop.csv', KD_COLUMNS,
               {'n_types': ds['T'], 'dataset': ds['name'], 'kdtree_ms_median': ms['kdtree_rerank'],
                'dense_ms_median': ms['exact_weighted'], 'ratio': ratio, 'stopped_for_T': 'yes' if stopped else 'no'})
    print(f'  k-d tree on {ds["name"]}: {ms["kdtree_rerank"]:.3f} ms against dense exact {ms["exact_weighted"]:.3f} ms '
          f'= {ratio:.1f}x' + (f' > {KD_STOP_RATIO:.0f}x: the k-d tree is stopped for T = {ds["T"]}' if stopped else ''))


# the chosen settings of the main study
def chosen_step4():
    return read_json(main_costs.CHOSEN_PATH)


# the chosen sketch settings for one size, from the per-size settings file: the chosen setting
# and, where it differs, the team setting (both are labelled "chosen")
def sketch_jobs(chosen, size):
    out = []
    for method in SKETCHES:
        configs = [chosen['chosen_by_size'][size][method]['config'], chosen['team_original']['settings'][method]]
        for c in sorted(set(configs), key=lambda c: main_costs.parse_config(c)['K']):
            out.append((method, c))
    if out != EXPECTED_SKETCHES[size]:
        raise SystemExit('STOP: the chosen settings for ' + size + ' are not the expected ones: ' + str(out))
    return out


# every method and setting to run on one dataset
def base_jobs(ds, chosen, kd_stopped):
    jobs = [(m, c, 'fixed') for m, c in FIXED if not (m == 'kdtree_rerank' and ds['T'] in kd_stopped)]
    if not HAVE_FAISS:
        raise SystemExit('STOP: faiss is not installed')
    jobs += [(m, c, 'chosen') for m, c in sketch_jobs(chosen, size_key(ds['size']))]
    return jobs


# run one dataset, then its memory processes, and save
def run_dataset(ds, split, chosen):
    if ds['name'] in skipped_names(split):
        print(f'  {ds["name"]}: skipped earlier (over 1.2 GB), see skipped_{split}.csv')
        return
    first = not os.path.exists(part_path(ds['name'], split, 'main'))
    outcome = run_rows(ds, split, base_jobs(ds, chosen, kd_stopped_types()), 'main')
    if first and outcome == 'ran':
        kd_check(ds, split)


# 9. The fallback

# every summary row of a dataset (main and fallback processes), by (method, config)
def rows_of(name, split):
    out = {}
    for f in sorted(os.listdir(PARTS)) if os.path.isdir(PARTS) else []:
        if f.startswith(name + '_' + split + '_') and f.endswith('.json') and not f.endswith('_watch.json'):
            for r in read_json(PARTS + '/' + f)['rows']:
                out[(r['method'], r['config'])] = r
    return out


# mean recall of one setting over the seeds
def mean_recall(datasets, split, method, full_config):
    by_seed = {}
    for ds in datasets:
        r = rows_of(ds['name'], split).get((method, full_config))
        if r is not None:
            by_seed[str(ds['seed'])] = float(r['recall_score_mean'])
    if not by_seed:
        return None, by_seed
    return sum(by_seed.values()) / len(by_seed), by_seed


# the signature lengths above this one
def larger_K(config):
    K = main_costs.parse_config(config)['K']
    return [k for k in K_LADDER if k > K]


# the config text of one LSH setting
def lsh_config(K, b, r):
    return 'K=' + str(K) + ',b=' + str(b) + ',r=' + str(r)


# the banding criterion (banding.choose) over the settings that could be run; with every
# setting available it gives exactly what banding.choose gives
def choose_available(means, available):
    if len(available) == len(BAND_SETTINGS):
        return banding_choose(means)
    passing = [s for s in available if means[s]['recall_score'] >= PASS]
    if not passing:
        best = sorted(available, key=lambda s: (-means[s]['recall_score'], means[s]['candidate_fraction'], s[0]))[0]
        return best, 'nothing passes'
    cheapest = sorted(passing, key=lambda s: (means[s]['candidate_fraction'], s[0]))[0]
    if BAND_CURRENT not in passing:
        return cheapest, '8x8 does not pass' if BAND_CURRENT in available else '8x8 could not be run'
    base = means[BAND_CURRENT]
    much_cheaper = [s for s in passing if s != BAND_CURRENT and
                    means[s]['candidate_fraction'] <= 0.5 * base['candidate_fraction']]
    if much_cheaper:
        return cheapest, 'another passing setting checks at most half as many candidates'
    return BAND_CURRENT, 'keep'


# where one banding result goes
def band_path(name, split, config):
    return BANDING + '/' + name + '_' + split + '_' + slug(config) + '.json'


# every banding setting on every dataset, graded only, one process each
def run_band_grid(datasets, split):
    results = {}
    for ds in datasets:
        if ds['name'] in skipped_names(split):
            continue
        for K, b, r in BAND_SETTINGS:
            config = lsh_config(K, b, r)
            path = band_path(ds['name'], split, config)
            if not os.path.exists(path):
                run = run_watched(['--split', split, '--child-band', ds['name'], str(K), str(r)],
                                  ds['name'] + ' banding ' + config)
                if run['status'] != 'ok' and not run['status'].startswith('stopped'):
                    print(run['tail'])
                    raise SystemExit('STOP: banding run ' + ds['name'] + ' ' + config + ' failed')
                write_json(path, {k: run[k] for k in ['status', 'wall_s', 'peak_one_process_bytes', 'result']})
            results[(ds['name'], (K, b, r))] = read_json(path)
    return results


# try longer signatures or other LSH settings when the chosen one is below 0.90
def fallback(n_types, size, split, chosen):
    path = PARTS + '/fallback_T' + str(n_types) + '_' + size_key(size) + '.json'
    if os.path.exists(path):
        print(f'  fallback for T = {n_types}, {size}: already done')
        return
    datasets = [d for d in group_datasets(n_types, size) if d['name'] not in skipped_names(split)]
    print(f'\nFallback for T = {n_types}, {size} profiles ({len(datasets)} datasets):')
    out = {'T': n_types, 'size': size_key(size), 'datasets': [d['name'] for d in datasets], 'methods': {}}
    jobs = sketch_jobs(chosen, size_key(size))

    # the scans: the next larger K, one at a time
    for method in ['wmh_scan', 'binary_minhash']:
        config = [c for m, c in jobs if m == method][0]
        mean, by_seed = mean_recall(datasets, split, method, config + ',chosen')
        if mean is None:
            raise SystemExit('STOP: no ' + method + ' rows for T = ' + str(n_types) + ', ' + str(size))
        entry = {'chosen_config': config, 'chosen_mean_recall_score': mean, 'chosen_by_seed': by_seed,
                 'needs_fallback': mean < PASS, 'tried': [], 'config': config, 'from_fallback': False, 'failure': False}
        print(f'  {method} {config}: mean recall_score {mean:.4f}' + (' < 0.90, try the next K' if mean < PASS else ''))
        if mean < PASS:
            entry['failure'] = True
            for K in larger_K(config):
                new = 'K=' + str(K) + ',seed=42'
                tag = 'fallback_' + method + '_K' + str(K)
                for ds in datasets:
                    run_rows(ds, split, [(method, new, 'fallback')], tag)
                m2, s2 = mean_recall(datasets, split, method, new + ',fallback')
                entry['tried'].append({'config': new, 'mean_recall_score': m2, 'by_seed': s2})
                print(f'    tried {new}: mean recall_score {m2:.4f}')
                if m2 >= PASS:
                    entry.update({'config': new, 'from_fallback': True, 'failure': False})
                    break
            if entry['failure']:
                # this file keeps the chosen K as the record; the combine step puts the
                # best K tried into chosen_settings_types.json (the failure case)
                print('    no K passes: recorded as a failure (the test split uses the best K tried on val)')
        out['methods'][method] = entry

    # LSH: the banding criterion, if any chosen LSH setting is below 0.90
    lsh_chosen = [c for m, c in jobs if m == 'lsh_rerank']
    entries = []
    failing = []
    for config in lsh_chosen:
        mean, by_seed = mean_recall(datasets, split, 'lsh_rerank', config + ',chosen')
        if mean is None:
            raise SystemExit('STOP: no lsh_rerank rows for T = ' + str(n_types) + ', ' + str(size))
        entries.append({'chosen_config': config, 'chosen_mean_recall_score': mean, 'chosen_by_seed': by_seed,
                        'needs_fallback': mean < PASS, 'config': config, 'from_fallback': False, 'failure': False})
        print(f'  lsh_rerank {config}: mean recall_score {mean:.4f}' + (' < 0.90' if mean < PASS else ''))
        if mean < PASS:
            failing.append(config)
    band = None
    if failing:
        print('  running the banding criterion (9 settings, graded only)')
        results = run_band_grid(datasets, split)
        means, left_out = {}, []
        for setting in BAND_SETTINGS:
            got = [results[(d['name'], setting)] for d in datasets]
            if any(g['status'] != 'ok' for g in got):
                left_out.append({'config': lsh_config(*setting), 'why': [g['status'] for g in got]})
                continue
            means[setting] = {'recall_score': sum(float(g['result']['recall_score_mean']) for g in got) / len(got),
                              'candidate_fraction': sum(float(g['result']['candidate_fraction_mean'])
                                                        for g in got) / len(got)}
        # the grid's chosen settings must give the chosen rows' numbers (same code, same data)
        for config in lsh_chosen:
            p = main_costs.parse_config(config)
            for d in datasets:
                g = results[(d['name'], (p['K'], p['b'], p['r']))]
                if g['status'] != 'ok':
                    continue
                main = rows_of(d['name'], split)[('lsh_rerank', config + ',chosen')]
                for col in CHECK_COLUMNS:
                    if abs(float(g['result'][col]) - float(main[col])) > TOLERANCE:
                        raise SystemExit('STOP: banding run ' + d['name'] + ' ' + config + ' ' + col +
                                         ' differs from the chosen row')
        chosen, reason = choose_available(means, list(means.keys()))
        chosen_config = lsh_config(*chosen)
        band = {'means': {lsh_config(*s): v for s, v in means.items()}, 'left_out': left_out,
                'chosen': chosen_config, 'reason': reason, 'nothing_passes': reason == 'nothing passes'}
        print(f'  banding criterion: {chosen_config} ({reason}); mean recall_score {means[chosen]["recall_score"]:.4f}' +
              (f'; left out (over 1.2 GB): {", ".join(x["config"] for x in left_out)}' if left_out else ''))
        if chosen_config not in lsh_chosen:
            tag = 'fallback_lsh_' + slug(chosen_config)
            for ds in datasets:
                run_rows(ds, split, [('lsh_rerank', chosen_config, 'fallback')], tag)
        for e in entries:
            if e['needs_fallback']:
                e.update({'config': chosen_config, 'from_fallback': chosen_config != e['chosen_config'],
                          'failure': band['nothing_passes'], 'banding_reason': reason})
    out['methods']['lsh_rerank'] = entries
    out['banding'] = band
    write_json(path, out)


# 10. Groups

# whether the lean loading check has passed
def lean_proof_passed():
    if not os.path.exists(LEAN_PROOF):
        return False
    text = open(LEAN_PROOF, 'r', encoding='utf-8').read()
    return LEAN_PROOF_LINE in text and 'STOP' not in text


# reasons a group cannot start yet
def group_refusal(group, split):
    reasons = []
    if not lean_proof_passed():
        reasons.append('the lean path proof has not passed (run python -m sketchsearch.types_lean_check; ' +
                       LEAN_PROOF + ')')
    if group != '10K':
        missing = [d['name'] for d in GROUPS['10K'] if not os.path.exists(part_path(d['name'], split, 'main'))
                   and d['name'] not in skipped_names(split)]
        if missing:
            reasons.append('the 10K datasets come first; not done yet: ' + ', '.join(missing))
        for n_types in [50, 200]:
            if not os.path.exists(PARTS + '/fallback_T' + str(n_types) + '_n10000.json'):
                reasons.append(f'the 10K fallback for T = {n_types} is not done yet')
    return reasons


# run every dataset of one group
def run_group(group, split):
    reasons = group_refusal(group, split)
    if reasons:
        print('Refusing to run group', group, 'because:')
        for r in reasons:
            print('  -', r)
        raise SystemExit(1)
    chosen = chosen_step4()
    start = time.perf_counter()
    print(f'\nGroup {group}: {len(GROUPS[group])} datasets, one process each, then one memory process per method.')
    for ds in GROUPS[group]:
        t0 = time.perf_counter()
        print(f'\n=== {ds["name"]} (T = {ds["T"]}, {ds["size"]} profiles) ===', flush=True)
        run_dataset(ds, split, chosen)
        print(f'  {ds["name"]} finished in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)
    for n_types, size in sorted({(d['T'], d['size']) for d in GROUPS[group]}):
        if n_types in [50, 200]:
            fallback(n_types, size, split, chosen)
    minutes = (time.perf_counter() - start) / 60
    print(f'\nSummary: group {group} finished in {minutes:.1f} min. Rows are in {PARTS}, per-query results in '
          f'{PER_QUERY}, memory in {MEMORY_PARTS}. Skipped datasets (if any) are in skipped_{split}.csv; '
          f'the k-d tree checks are in kdtree_stop.csv.')


# 11. Combine

# collect every part into the summary and cost files
def combine(split):
    rows, costs, missing, skipped = [], [], [], sorted(skipped_names(split))
    names = [d['name'] for d in (DATASETS if split == 'val' else TEST_DATASETS)]
    for name in names:
        if not os.path.exists(part_path(name, split, 'main')):
            if name not in skipped:
                missing.append(name)
            continue
        for f in sorted(os.listdir(PARTS)):
            if f.startswith(name + '_' + split + '_') and f.endswith('.json') and not f.endswith('_watch.json'):
                part = read_json(PARTS + '/' + f)
                for (method, config, label), row, cost in zip(part['jobs'], part['rows'], part['costs']):
                    mem_path = memory_path(name, split, method, config)
                    mem = read_json(mem_path) if os.path.exists(mem_path) else None
                    if mem is not None and mem['status'] == 'ok':
                        cost['os_build_peak_bytes'] = mem['result']['os_build_peak_bytes']
                        cost['os_resident_bytes'] = mem['result']['os_resident_bytes']
                        cost['os_baseline_bytes'] = mem['result']['baseline_private']
                        cost['os_counter'] = mem['result']['counter']
                        if mem['result']['peak_at_imports']:
                            cost['memory_note'] = (cost['memory_note'] + '; ' if cost['memory_note'] else '') + \
                                'peak not above the import peak: os_build_peak_bytes is an upper bound'
                    else:
                        why = 'no memory process' if mem is None else mem['status']
                        cost['memory_note'] = (cost['memory_note'] + '; ' if cost['memory_note'] else '') + \
                            'operating system memory: ' + why
                    if method == 'faiss_ivf_rerank':
                        cost['memory_note'] += ('; os numbers include a one-time block (about 135 MB at T = 50 and '
                                                '200) that the library inside FAISS keeps after its first training; '
                                                'it stays after the index is deleted (faiss_memory_probe.txt)')
                    rows.append(row)
                    costs.append(cost)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    labels = {'fixed': 0, 'chosen': 1, 'fallback': 2}
    keyed = sorted(zip(rows, costs), key=lambda rc: (names.index(rc[0]['dataset']), order[rc[0]['method']],
                                                      labels[rc[0]['config'].rsplit(',', 1)[1]],
                                                      main_costs.parse_config(main_costs.strip_label(rc[0]['config'])).get('K', 0)
                                                      if rc[0]['method'] in SKETCHES else 0, rc[0]['config']))
    rows = [r for r, _ in keyed]
    costs = [c for _, c in keyed]
    write_summary(OUT + '/summary_' + split + '.csv', rows)
    os.makedirs(OUT, exist_ok=True)
    f = open(OUT + '/costs_' + split + '.csv', 'w', newline='')
    w = csv.DictWriter(f, fieldnames=COST_COLUMNS, restval='')
    w.writeheader()
    for c in costs:
        w.writerow(c)
    f.close()
    env = dict(main_costs.environment(split), suite='types', one_thread=ONE_THREAD)
    import faiss
    import scipy
    import sklearn
    env['packages'].update({'faiss-cpu': faiss.__version__, 'scipy': scipy.__version__,
                            'scikit-learn': sklearn.__version__})
    write_json(OUT + '/environment_' + split + '.json', env)
    calibration = write_calibration(rows, costs) if split == 'val' else []
    if split == 'val':
        settings = write_chosen_types(rows, missing, skipped)
    print_tables(rows, costs)
    print_calibration(calibration)
    complete = not missing
    print()
    print(f'Summary: {len(rows)} method/setting rows from {len(names) - len(missing) - len(skipped)} of {len(names)} '
          f'datasets ({split}).' + ('' if complete else ' NOT COMPLETE, still to run: ' + ', '.join(missing) + '.') +
          (' Skipped for memory: ' + ', '.join(skipped) + '.' if skipped else ''))
    print('Memory columns: os_build_peak_bytes and os_resident_bytes (operating system counters, one fresh '
          'process per method). tm_* columns are the main-study tracemalloc numbers, where they could be measured.')
    print('Saved', OUT + '/summary_' + split + '.csv', 'and', OUT + '/costs_' + split + '.csv')
    if split == 'val':
        print('Saved', CHOSEN_TYPES_PATH, '(complete: ' + str(settings['complete']) + ')')
        print('Saved', OUT + '/calibration_lsh_100k.csv')


# T = 10 at 100K: process counters (this run) next to the main-study tracemalloc numbers
def write_calibration(rows, costs):
    step5 = {}
    for r in read_csv(STEP5_COSTS):
        step5[(r['dataset'], r['method'], main_costs.strip_label(r['config']))] = r
    out = []
    for row, cost in zip(rows, costs):
        if row['method'] != 'lsh_rerank' or row['n_features'] != 10 or row['n_index'] != 100000:
            continue
        old = step5.get((row['dataset'], 'lsh_rerank', main_costs.strip_label(row['config'])))
        if old is None or cost.get('os_build_peak_bytes') in [None, '']:
            continue
        line = {'dataset': row['dataset'], 'config': main_costs.strip_label(row['config']),
                'step5_tm_build_peak_bytes': int(old['measured_build_peak_bytes']),
                'step5_tm_resident_bytes': int(old['measured_resident_bytes']),
                'step5_tm_resident_total_bytes': int(old['measured_resident_total_bytes']),
                'os_build_peak_bytes': cost['os_build_peak_bytes'], 'os_resident_bytes': cost['os_resident_bytes']}
        line['peak_gap_bytes'] = line['os_build_peak_bytes'] - line['step5_tm_build_peak_bytes']
        line['resident_gap_bytes'] = line['os_resident_bytes'] - line['step5_tm_resident_total_bytes']
        line['peak_ratio'] = line['os_build_peak_bytes'] / line['step5_tm_build_peak_bytes']
        line['resident_ratio'] = line['os_resident_bytes'] / line['step5_tm_resident_total_bytes']
        out.append(line)
    if out:
        f = open(OUT + '/calibration_lsh_100k.csv', 'w', newline='')
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        for line in out:
            w.writerow(line)
        f.close()
    return out


# print the two memory measurements side by side
def print_calibration(lines):
    if not lines:
        return
    print('\nCalibration, LSH at T = 10, 100K: main-study tracemalloc against the operating system counters (MB):')
    print(f"  {'dataset':15s} {'config':16s} {'tm peak':>9s} {'os peak':>9s} {'tm resid total':>15s} {'os resid':>9s}")
    for x in lines:
        print(f"  {x['dataset']:15s} {x['config']:16s} {x['step5_tm_build_peak_bytes'] / 1e6:9.1f} "
              f"{x['os_build_peak_bytes'] / 1e6:9.1f} {x['step5_tm_resident_total_bytes'] / 1e6:15.1f} "
              f"{x['os_resident_bytes'] / 1e6:9.1f}")


# the setting per (T, size, method), and whether it came from the fallback
def write_chosen_types(rows, missing, skipped):
    step4 = chosen_step4()
    _, commit = main_costs.git_output(['rev-parse', 'HEAD'])
    _, changes = main_costs.git_output(['status', '--porcelain'])
    out = {'date': time.strftime('%Y-%m-%d'), 'git_commit': commit, 'git_uncommitted_changes': changes != '',
           'split_used': 'val', 'test_split_opened': False, 'pass_recall_score': PASS,
           'complete': not missing, 'missing_datasets': missing, 'skipped_datasets': skipped,
           'rules': {'jobs': 'one process per dataset, memory limit 1.2 GB per process',
                     'fixed_methods': 'exact_weighted, sparse_exact, exact_binary, FAISS IVF (nlist = sqrt(n), nprobe 8, '
                                      '50 candidates) and k-d tree (50 candidates) have no setting to choose',
                     'chosen': 'the per-size settings (results/synthetic/chosen_settings.json): wmh_scan K=64 and '
                               'binary_minhash K=32 at 10K and 100K; LSH K=64, 8x8 at 10K and both K=64, 8x8 and '
                               'K=128, 8x16 at 100K',
                     'fallback': 'only at T = 50 and 200, only for a chosen sketch setting whose mean val recall_score '
                               'over the 3 seeds is below 0.90: scans try the next larger K in {32, 64, 128} until one '
                               'passes (else a failure); LSH uses the banding criterion on val (a failure if nothing '
                               'passes)',
                     'failure': 'for every sketch method: when nothing passes 0.90, the test split uses the setting with the highest mean val '
                                'recall_score among those tried on val (ties: the smaller K), and the chosen setting '
                                'is kept only as chosen_config. For LSH this is what the banding criterion already picks',
                     'kdtree_stop': 'the k-d tree is stopped for a T when its median val query time is more than 10 '
                                    'times dense exact on the same dataset'},
           'kdtree_stopped_for_T': sorted(kd_stopped_types()), 'settings': {}}
    for n_types in TYPE_COUNTS:
        for size in SIZES:
            sk = size_key(size)
            datasets = [d for d in group_datasets(n_types, size) if d['name'] not in skipped]
            done = [d for d in datasets if os.path.exists(part_path(d['name'], 'val', 'main'))]
            if not done:
                continue
            place = out['settings'].setdefault('T' + str(n_types), {}).setdefault(sk, {})
            for method, config in FIXED:
                if method == 'kdtree_rerank' and n_types in kd_stopped_types():
                    mean, by_seed = mean_recall(done, 'val', method, config + ',fixed')
                    place[method] = [{'config': config, 'stopped': 'k-d tree stopped for this T (kdtree_stop.csv)',
                                      'mean_recall_score': mean, 'by_seed': by_seed, 'from_fallback': False}]
                    continue
                mean, by_seed = mean_recall(done, 'val', method, config + ',fixed')
                place[method] = [{'config': config, 'label': 'fixed', 'from_fallback': False,
                                  'mean_recall_score': mean, 'by_seed': by_seed}]
            fallback_path = PARTS + '/fallback_T' + str(n_types) + '_' + sk + '.json'
            decision = read_json(fallback_path) if os.path.exists(fallback_path) else None
            if n_types in [50, 200] and decision is None:
                place['fallback_rule'] = 'not run yet'
            for method, config in sketch_jobs(step4, sk):
                mean, by_seed = mean_recall(done, 'val', method, config + ',chosen')
                entry = {'chosen_config': config, 'config': config, 'label': 'chosen', 'from_fallback': False,
                         'mean_recall_score': mean, 'by_seed': by_seed, 'n_seeds': len(by_seed),
                         'passes': mean is not None and mean >= PASS}
                if decision is not None:
                    found = decision['methods'][method]
                    found = found if isinstance(found, list) else [found]
                    for d in found:
                        if d['chosen_config'] == config:
                            entry.update({'config': d['config'], 'from_fallback': d['from_fallback'],
                                          'failure': d['failure'], 'needs_fallback': d['needs_fallback']})
                            if 'tried' in d:
                                entry['tried'] = d['tried']
                            if d['from_fallback']:
                                entry['label'] = 'fallback'
                                m2, s2 = mean_recall(done, 'val', method, d['config'] + ',fallback')
                                if m2 is None:        # the banding criterion chose a setting already run as chosen
                                    m2, s2 = mean_recall(done, 'val', method, d['config'] + ',chosen')
                                entry['mean_recall_score'], entry['by_seed'] = m2, s2
                                entry['passes'] = m2 is not None and m2 >= PASS
                    if method == 'lsh_rerank' and decision.get('banding'):
                        entry['banding'] = {k: decision['banding'][k] for k in ['chosen', 'reason', 'nothing_passes',
                                                                                'left_out']}
                    if method in ['wmh_scan', 'binary_minhash'] and entry.get('failure'):
                        # the failure case: the test split takes the best K tried on val
                        best, best_mean = best_tried(config, mean, entry.get('tried', []))
                        if best != config:
                            m2, s2 = mean_recall(done, 'val', method, best + ',fallback')
                            if abs(m2 - best_mean) > TOLERANCE:
                                raise SystemExit('STOP: ' + method + ' ' + best + ' mean differs from the fallback file')
                            entry.update({'config': best, 'label': 'fallback', 'from_fallback': True,
                                          'mean_recall_score': m2, 'by_seed': s2, 'passes': False})
                if entry['config'] != config:
                    entry['chosen_mean_recall_score'] = mean
                entry['result'] = ('passes' if entry['passes'] else
                                   'failure; best tried on val' if entry.get('failure') else 'below 0.90')
                place.setdefault(method, []).append(entry)
    write_json(CHOSEN_TYPES_PATH, out)
    return out


# the setting with the highest mean val recall_score among the chosen one and the
# ones tried; on a tie the smaller K wins (it costs less)
def best_tried(chosen_config, chosen_mean, tried):
    options = [(chosen_config, chosen_mean)] + [(t['config'], t['mean_recall_score']) for t in tried]
    options.sort(key=lambda o: (-o[1], main_costs.parse_config(o[0])['K']))
    return options[0]


# the mean of the filled values, or None
def mean_of(values):
    good = [float(v) for v in values if v not in ['', None]]
    return sum(good) / len(good) if good else None


# a number in a fixed width, or a dash
def fmt(value, scale=1.0, width=8, digits=2):
    if value is None:
        return ' ' * (width - 1) + '-'
    return f'{value / scale:{width}.{digits}f}'


# print the results by number of types and size
def print_tables(rows, costs):
    print('\nMean of the seeds of each T and size (val). recall = recall_score_mean; binary_minhash against exact_binary.')
    print('os peak / os resid MB: operating system private memory of a fresh process per method, minus its baseline '
          '(loading included). tm resid total MB: the main-study tracemalloc number (blank where not measured).')
    for size in SIZES:
        for n_types in TYPE_COUNTS:
            picked = [(r, c) for r, c in zip(rows, costs) if r['n_index'] == size and r['n_features'] == n_types]
            if not picked:
                continue
            print(f'\nT = {n_types}, {size} profiles ({len(set(r["dataset"] for r, _ in picked))} datasets)')
            print(f"{'method':16s} {'config':24s} {'n':>2s} {'recall':>6s} {'query ms':>9s} {'build s':>8s} "
                  f"{'index MB':>9s} {'os peak':>8s} {'os resid':>8s} {'tm resid':>8s} {'sign ms':>8s} "
                  f"{'batch ms/prof':>13s} {'reg/10':>6s}")
            groups = {}
            for r, c in picked:
                groups.setdefault((r['method'], r['config']), []).append((r, c))
            for (method, config), g in groups.items():
                rs = [x[0] for x in g]
                cs = [x[1] for x in g]
                print(f"{method:16s} {config:24s} {len(g):2d} {mean_of([r['recall_score_mean'] for r in rs]):6.3f} "
                      f"{fmt(mean_of([r['query_ms_median'] for r in rs]), 1, 9, 3)} "
                      f"{fmt(mean_of([r['build_s'] for r in rs]), 1, 8, 2)} "
                      f"{fmt(mean_of([r['index_bytes'] for r in rs]), 1e6, 9, 2)} "
                      f"{fmt(mean_of([c.get('os_build_peak_bytes') for c in cs]), 1e6, 8, 1)} "
                      f"{fmt(mean_of([c.get('os_resident_bytes') for c in cs]), 1e6, 8, 1)} "
                      f"{fmt(mean_of([c.get('tm_resident_total_bytes') for c in cs]), 1e6, 8, 1)} "
                      f"{fmt(mean_of([c['query_sign_ms_median'] for c in cs]), 1, 8, 3)} "
                      f"{fmt(mean_of([c['batch_sign_ms_per_profile'] for c in cs]), 1, 13, 4)} "
                      f"{fmt(mean_of([c['region_agreement_by10'] for c in cs]), 1, 6, 3)}")
    print('\nBatch signing time per profile (ms), mean over the seeds and sizes, by T:')
    for method in SKETCHES:
        for K in K_LADDER:
            line = []
            for n_types in TYPE_COUNTS:
                v = mean_of([c['batch_sign_ms_per_profile'] for r, c in zip(rows, costs)
                             if r['method'] == method and r['n_features'] == n_types and
                             main_costs.parse_config(main_costs.strip_label(r['config']))['K'] == K])
                line.append(f'T = {n_types}: ' + ('-' if v is None else f'{v:.4f}'))
            if any(not x.endswith('-') for x in line):
                print(f'  {method:15s} K={K:<4d}', '   '.join(line))
    print('Query times are search only: in our offline setting all profiles are signed once in advance.')


# 12. The test split

# the test split needs the combined val results (the chosen settings for each T)
def test_refusal_reasons():
    reasons = []
    if not os.path.exists(CHOSEN_TYPES_PATH):
        reasons.append(CHOSEN_TYPES_REL + ' does not exist (run --split val --combine first).')
    elif not read_json(CHOSEN_TYPES_PATH).get('complete'):
        reasons.append(CHOSEN_TYPES_REL + ' says the val run is not complete.')
    return reasons


# the jobs of one dataset from chosen_settings_types.json
def test_jobs(ds, chosen_types):
    place = chosen_types['settings']['T' + str(ds['T'])][size_key(ds['size'])]
    jobs = []
    for method in METHOD_ORDER:
        for e in place.get(method, []):
            if 'stopped' in e or (method, e['config']) in [(m, c) for m, c, _ in jobs]:
                continue                     # stopped, or the same setting already listed
            jobs.append((method, e['config'], e['label']))
    return jobs


# the T = 50 and 200 datasets only; the T = 10 datasets are tested by
# python -m sketchsearch.costs --split test.
# Memory limit: 1.4 GB for every process of the T = 200 100K datasets, 1.2 GB for
# the rest (memory_limit). A process over its limit is recorded in skipped_test.csv
# and never run again: a stopped timing process skips its dataset, a stopped
# memory process leaves only that row's memory blank.
def run_test():
    chosen_types = read_json(CHOSEN_TYPES_PATH)
    for ds in TEST_DATASETS:
        print(f'\n=== {ds["name"]} (test, memory limit {memory_limit(ds, "test") / 1e9:.1f} GB) ===', flush=True)
        if ds['name'] in skipped_names('test'):
            print(f'  {ds["name"]}: skipped earlier (over its memory limit), not retried')
            continue
        run_rows(ds, 'test', test_jobs(ds, chosen_types), 'main')
    combine('test')


# 13. Self-check

# small made-up cases, no data needed
def self_check():
    assert larger_K('K=32,seed=42') == [64, 128] and larger_K('K=64,b=8,r=8') == [128] and \
        larger_K('K=128,seed=42') == []
    assert seed_noise('T200_n100000_s2') == ('2', '0') and seed_noise('n10000_seed1') == ('1', '0')
    assert len(DATASETS) == 18 and [len(GROUPS[g]) for g in GROUPS] == [9, 3, 3, 3]
    assert slug('K=64,b=8,r=8') == 'K64_b8_r8'
    # the test memory limit: 1.4 GB only for the T = 200 100K test datasets
    limits = {(d['T'], d['size']): memory_limit(d, 'test') for d in TEST_DATASETS}
    assert limits == {(50, 10000): 1.2e9, (50, 100000): 1.2e9, (200, 10000): 1.2e9, (200, 100000): 1.4e9}
    assert all(memory_limit(d, 'val') == MEMORY_LIMIT_BYTES for d in DATASETS)
    # the failure case: the highest mean among those tried, the smaller K on a tie
    tried = [{'config': 'K=64,seed=42', 'mean_recall_score': 0.6}, {'config': 'K=128,seed=42', 'mean_recall_score': 0.7}]
    assert best_tried('K=32,seed=42', 0.5, tried) == ('K=128,seed=42', 0.7)
    assert best_tried('K=32,seed=42', 0.8, tried) == ('K=32,seed=42', 0.8)
    assert best_tried('K=32,seed=42', 0.7, tried) == ('K=32,seed=42', 0.7)
    # the banding criterion copy gives banding.choose's answer with every setting, and works with one left out
    rng = np.random.default_rng(1)
    for _ in range(200):
        means = {s: {'recall_score': float(rng.uniform(0.6, 1.0)), 'candidate_fraction': float(rng.uniform(0, 0.2))}
                 for s in BAND_SETTINGS}
        assert choose_available(means, list(BAND_SETTINGS)) == banding_choose(means)
        some = [s for s in BAND_SETTINGS if s != (128, 32, 4)]
        chosen, _ = choose_available(means, some)
        assert chosen in some
    # the jobs of a 100K dataset from the per-size settings file
    chosen = chosen_step4()
    jobs = base_jobs({'T': 50, 'size': 100000}, chosen, set())
    assert [m for m, _, _ in jobs] == METHOD_ORDER[:5] + ['wmh_scan', 'binary_minhash', 'lsh_rerank', 'lsh_rerank']
    assert [m for m, _, _ in base_jobs({'T': 50, 'size': 10000}, chosen, {50})].count('kdtree_rerank') == 0
    # every exact-style method finds the true top 10 on a tiny index where the
    # candidate lists hold every row (k-d tree 50 >= 30 rows; FAISS nprobe 8 >= 5 lists)
    counts = np.zeros((30, 60), dtype=np.uint8)
    for i in range(30):
        counts[i] = np.bincount(rng.integers(0, 12, size=N_NEIGHBORS), minlength=60)
    index = {'counts': counts, 'ids': np.arange(100, 130, dtype=np.int64), 'rows': np.arange(30)}
    queries = {'counts': counts[[0, 7]], 'ids': np.array([1, 2]), 'rows': np.array([0, 7])}
    want = None
    for method in ['exact_weighted', 'sparse_exact', 'faiss_ivf_rerank', 'kdtree_rerank']:
        built, _, _ = build_types(method, 'none', index)
        search = make_search_types(method, 'none', built, index, queries, None)
        got = [(search(i)[0].tolist(), [float(s) for s in search(i)[1]]) for i in range(2)]
        want = got if want is None else want
        assert got == want, method + ' differs from exact search on the tiny index'
    # memory counters are there
    c = os_counters()
    assert c['private'] > 0 and c['peak_private'] >= c['private']
    print('Self-check passed: dataset list and groups, next-K ladder, the failure case (best tried), '
          'the test memory limits (1.4 GB only for T = 200 100K test), '
          'the banding criterion copy (same answer as '
          'banding.choose on 200 random cases), the jobs from the per-size settings file, exact/sparse/FAISS/k-d tree agree on '
          'a tiny index, and the memory counters can be read.')


# 14. Main

# copy everything printed into a file
def start_console_log(path):
    if path is None:
        return
    path = os.path.abspath(path)
    if os.path.exists(path):
        raise SystemExit('Refusing to start: ' + path + ' already exists.')
    from .save_output import save_output
    save_output(path)


# read the options and run one group, the combine step or the test split
def main(argv=None):
    parser = argparse.ArgumentParser(description='The many-cell-types study (see the top of types_suite.py).')
    parser.add_argument('--split', required=True, choices=['val', 'test'])
    parser.add_argument('--group', choices=list(GROUPS.keys()))
    parser.add_argument('--combine', action='store_true')
    parser.add_argument('--console-log')
    parser.add_argument('--child-dataset')
    parser.add_argument('--tag', default='main')
    parser.add_argument('--jobs')
    parser.add_argument('--tm')
    parser.add_argument('--child-memory', nargs=3, metavar=('DATASET', 'METHOD', 'CONFIG'))
    parser.add_argument('--child-band', nargs=3, metavar=('DATASET', 'K', 'R'))
    args = parser.parse_args(argv)

    # child processes, started by the parent below
    if args.child_dataset:
        child_dataset(args.child_dataset, args.split, args.tag, [tuple(p) for p in json.loads(args.jobs)],
                      json.loads(args.tm))
        return
    if args.child_memory:
        child_memory(args.child_memory[0], args.split, args.child_memory[1], args.child_memory[2])
        return
    if args.child_band:
        child_band(args.child_band[0], args.split, int(args.child_band[1]), int(args.child_band[2]))
        return

    if args.split == 'test':
        reasons = test_refusal_reasons()
        if reasons:
            print('Refusing to run the types suite on the test split, because:')
            for r in reasons:
                print('  -', r)
            raise SystemExit(1)
        if args.group or args.combine:
            raise SystemExit('Refusing: the test run takes no --group or --combine.')
    if sum([bool(args.group), args.combine, args.split == 'test']) != 1:
        raise SystemExit('Give exactly one of --group or --combine (or --split test).')

    start_console_log(args.console_log)
    self_check()
    if args.split == 'test':
        run_test()
    elif args.group:
        run_group(args.group, args.split)
    else:
        combine(args.split)



# every part of the many-cell-types study, in order. Each part runs in its own
# process, the same as running it from the command line. Parts already done are
# skipped, so this can be stopped and started again. The 100,000 datasets take hours.
def run(split='val'):
    def part(module, *args):
        env = dict(os.environ)
        env['PYTHONPATH'] = REPO + os.pathsep + env.get('PYTHONPATH', '')
        subprocess.run([sys.executable, '-u', '-m', 'sketchsearch.' + module] + list(args), env=env, check=True)

    if split == 'test':
        part('types_suite', '--split', 'test')
        return
    for size in ['10000', '100000']:
        part('gen_types', '--types', '50', '200', '--seeds', '0', '1', '2', '--size', size)
    part('types_lean_check')
    for group in ['10K', 'T10_100K', 'T50_100K', 'T200_100K']:
        part('types_suite', '--split', 'val', '--group', group)
    part('types_suite', '--split', 'val', '--combine')


if __name__ == '__main__':
    main()
