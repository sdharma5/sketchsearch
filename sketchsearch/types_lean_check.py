"""Shaker's part: a check that the low-memory loading changes no answer.
run() compares both ways of loading on the nine 10,000-neighborhood datasets."""

# How it works
# The current path (costs.py of the main study): load_dataset (float64 table, then uint8
# counts), apply_split, and one float64 profile table counts / 25 kept for the
# whole run. The lean path (types_suite.load_lean and build_types): lean_load
# (uint8 counts, read a block of rows at a time), apply_split, the full table
# dropped, and the float64 profiles made only while a method needs them.
#
# On all nine 10K datasets (T = 10, 50, 200; seeds 0, 1, 2), val split, for every
# method and setting of the suite (dense exact, sparse exact, binary exact, FAISS
# IVF + re-scoring, k-d tree + re-scoring, wmh_scan K=64, binary_minhash K=32,
# LSH K=64 8x8 and K=128 8x16), both paths must give identical per-query IDs,
# scores and candidate counts, and identical index, query and split arrays.
# Nothing is timed. It also shows how much numpy memory each path needs to load
# (tracemalloc).
#
# Run from the project folder (a few minutes):
#     python -m sketchsearch.types_lean_check
# Everything printed is saved to results/synthetic_types/final/lean_path_check.txt.
# The 100K groups of the types suite refuse to start unless that file ends in
# "LEAN PATH IDENTICAL".

import os
import sys
import time
import tracemalloc

import numpy as np


from . import costs as main_costs  # noqa: E402
from . import types_suite as ts  # noqa: E402
from .shared_any import N_NEIGHBORS, apply_split, load_dataset, load_split, run_queries  # noqa: E402
from .comparison import FAISS_NPROBE, build_kdtree, faiss_candidates, kdtree_candidates, rerank  # noqa: E402
from .hexagon import build_faiss  # noqa: E402
from .lean_load import self_check_lean  # noqa: E402
from .save_output import save_output  # noqa: E402
from .sparse_exact import expand, sparse_search  # noqa: E402

ALL_SETTINGS = [(m, c) for m, c in ts.FIXED] + ts.EXPECTED_SKETCHES['n100000']     # every 10K and 100K setting
ARRAY_KEYS = ['rows', 'counts', 'ids', 'samples', 'regions']


# load one dataset the usual way
def current_path(data_dir, split):
    data = load_dataset(data_dir)
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts[split]
    index_profiles = index['counts'] / N_NEIGHBORS        # one table, kept for the whole run (main study)
    return data, index, queries, index_profiles


# the main-study way for its five methods; the notebook way for FAISS and the k-d tree
def current_search(method, config, index, queries, index_profiles, data_dir):
    q_profiles = queries['counts'] / N_NEIGHBORS
    if method == 'sparse_exact':
        X = expand(index['counts'])
        return lambda i: sparse_search(X, queries['counts'][i], index['ids'])
    if method in ['faiss_ivf_rerank', 'kdtree_rerank']:
        sums = index['counts'].sum(axis=1, dtype=np.float64)
        if method == 'faiss_ivf_rerank':
            built = build_faiss(index_profiles, FAISS_NPROBE)
            return lambda i: rerank(faiss_candidates(built, q_profiles[i]), queries['counts'][i], index, sums)
        tree, _ = build_kdtree(index_profiles)
        return lambda i: rerank(kdtree_candidates(tree, q_profiles[i]), queries['counts'][i], index, sums)
    built, _, _ = main_costs.build(method, config, index, index_profiles)
    file_sigs = main_costs.signature_file(data_dir, method, config)
    return main_costs.make_search(method, config, built, index, queries, file_sigs)


# the top 10 of one method, loading the lean way
def lean_search(method, config, index, queries, data_dir):
    built, _, _ = ts.build_types(method, config, index)
    for part in ts.NOT_HELD.get(method, []):
        del built[part]
    file_sigs = ts.signature_file(data_dir, method, config)
    return ts.make_search_types(method, config, built, index, queries, file_sigs)


# results as plain lists, so two runs can be compared
def as_lists(results):
    return [(r['query_id'], r['result_ids'], r['scores'], r['n_candidates']) for r in results]


# check two loads give the same arrays
def same_arrays(a, b, where):
    for key in ARRAY_KEYS:
        x, y = a[key], b[key]
        if x is None or y is None:
            if not (x is None and y is None):
                raise SystemExit('STOP: ' + where + ' ' + key + ' is missing in one path')
            continue
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            raise SystemExit('STOP: ' + where + ' ' + key + ' differs between the paths')


# numpy memory needed to load, by each path (tracemalloc peak)
def load_peaks(data_dir):
    tracemalloc.start()
    out = current_path(data_dir, 'val')
    current = tracemalloc.get_traced_memory()[1]
    out = None
    tracemalloc.stop()
    tracemalloc.start()
    out = ts.load_lean(data_dir, 'val')
    lean = tracemalloc.get_traced_memory()[1]
    out = None
    tracemalloc.stop()
    return current, lean


# check that the low-memory loading gives exactly the same answers
def run():
    main()


# compare both ways on the nine 10000 datasets and save
def main():
    save_output(ts.LEAN_PROOF)
    self_check_lean()
    ts.self_check()
    start = time.perf_counter()
    n_lists = 0
    print()
    print('Per-query comparison, val split, current path against lean path:')
    for ds in ts.GROUPS['10K']:
        t0 = time.perf_counter()
        _, index_c, queries_c, index_profiles = current_path(ds['dir'], 'val')
        index_l, queries_l, n_types = ts.load_lean(ds['dir'], 'val')
        if n_types != ds['T']:
            raise SystemExit('STOP: ' + ds['name'] + ' has ' + str(n_types) + ' types')
        same_arrays(index_c, index_l, ds['name'] + ' index')
        same_arrays(queries_c, queries_l, ds['name'] + ' val queries')
        for method, config in ALL_SETTINGS:
            a = as_lists(run_queries(current_search(method, config, index_c, queries_c, index_profiles, ds['dir']),
                                     queries_c['ids'], warmup=0))
            b = as_lists(run_queries(lean_search(method, config, index_l, queries_l, ds['dir']),
                                     queries_l['ids'], warmup=0))
            for x, y in zip(a, b):
                if x != y:
                    raise SystemExit(f'STOP: {ds["name"]} {method} {config}: query {x[0]} gives {x[1:]} on the '
                                     f'current path and {y[1:]} on the lean path')
            if len(a) != len(b):
                raise SystemExit('STOP: different numbers of queries')
            n_lists += len(a)
        print(f'  {ds["name"]:16s} T = {n_types:3d}: {len(ALL_SETTINGS)} methods/settings x {len(queries_c["ids"])} queries '
              f'identical (IDs, scores, candidate counts); index, query and split arrays identical '
              f'({time.perf_counter() - t0:.0f} s)', flush=True)

    print()
    print('Numpy memory needed to load one dataset (tracemalloc peak), current path against lean path:')
    for name in ['n10000_seed0', 'T50_n10000_s0', 'T200_n10000_s0']:
        current, lean = load_peaks(ts.BY_NAME[name]['dir'])
        print(f'  {name:16s} current {current / 1e6:7.1f} MB, lean {lean / 1e6:7.1f} MB')
    print('  The current path grows with rows x T x 8 bytes several times over; at 140000 x 200 '
          'that is about 1.34 GB for load_dataset alone, so the lean path is used for every suite dataset.')
    print()
    print(ts.LEAN_PROOF_LINE + f': {n_lists} result lists (9 datasets x {len(ALL_SETTINGS)} methods/settings x '
          f'200 val queries) are the same on both paths.')
    print(f'Summary: the lean path (lean_load, split, profiles only while needed) gives exactly the answers of the '
          f'current path for every suite method on all nine 10K datasets at T = 10, 50 and 200. '
          f'Took {(time.perf_counter() - start) / 60:.1f} min. Saved {ts.LEAN_PROOF}.')


if __name__ == '__main__':
    main()
