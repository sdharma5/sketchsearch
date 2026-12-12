"""Shaker's part: exact weighted Jaccard search on a sparse table, for many cell types.
main() checks it against the normal exact search."""

# How it works
# Each profile has whole-number counts that add to 25. Count c of type t becomes
# c ones, in the columns (t, level 1), (t, level 2), ..., (t, level c). So every
# profile has exactly 25 ones, whatever the number of types T, and the table has
# T * 25 columns. It is stored as a CSR matrix X.
#
# For a query q expanded the same way, m = X @ q counts the (type, level) pairs
# two profiles share, which is the sum over types of min(count, query count).
# In profile units that is m / 25, and weighted Jaccard = (m / 25) / (2 - m / 25)
# (profiles add to 1, so the sum of maximums is 2 minus the sum of minimums).
# The code uses the same value written on whole numbers, m / (50 - m), so there
# is one division and no rounding before it (the dense search does the same).
# Top 10: highest score first, ties go to the smaller ID.
#
# Run from the top folder of the repository:
#     python -m sketchsearch.sparse_exact
# It runs a self-check, then the proof: on every val query of 10K seed 0 at
# T = 10, 50 and 200, the top-10 IDs and scores must be identical to the dense
# exact search (common.exact_weighted_search). If not, it stops and says where.
# Everything it prints is also saved to results/synthetic_types/sparse_exact_check.txt.

import os
import sys
import time

import numpy as np
from scipy import sparse


from .shared_any import (DATA_FOLDER, N_NEIGHBORS, TOP, apply_split, exact_weighted_search,  # noqa: E402
                    PROJECT, load_dataset, load_split, top10)
from .save_output import save_output  # noqa: E402

LEVELS = N_NEIGHBORS          # a count is at most 25, so 25 levels per type
PROOF_DATASETS = {10: DATA_FOLDER + '/n10000_seed0',
                  50: DATA_FOLDER + '/synthetic_types/T50_n10000_s0',
                  200: DATA_FOLDER + '/synthetic_types/T200_n10000_s0'}


# CSR matrix with one row per profile and T * 25 columns of 0/1
def expand(counts):
    counts = np.asarray(counts)
    n, n_types = counts.shape
    if not np.all(counts.sum(axis=1) == N_NEIGHBORS):
        raise ValueError('every profile must have counts adding to ' + str(N_NEIGHBORS))
    rows, types = np.nonzero(counts)                        # row by row, types in order
    c = counts[rows, types].astype(np.int64)
    # level 0 .. c - 1 for each (row, type): position inside its run of c
    starts = np.repeat(np.cumsum(c) - c, c)
    levels = np.arange(c.sum()) - starts
    cols = np.repeat(types.astype(np.int64), c) * LEVELS + levels
    indptr = np.arange(0, n * N_NEIGHBORS + 1, N_NEIGHBORS, dtype=np.int64)   # exactly 25 per row
    data = np.ones(len(cols), dtype=np.uint8)
    return sparse.csr_matrix((data, cols.astype(np.int32), indptr), shape=(n, n_types * LEVELS))


# the same expansion for one query, as a dense 0/1 vector of length T * 25
def query_vector(q_counts):
    q_counts = np.asarray(q_counts)
    v = np.zeros(len(q_counts) * LEVELS, dtype=np.int32)
    for t in np.flatnonzero(q_counts):
        v[t * LEVELS:t * LEVELS + int(q_counts[t])] = 1
    return v


# what a query needs: the CSR arrays and the IDs
def index_bytes(X, ids):
    return X.data.nbytes + X.indices.nbytes + X.indptr.nbytes + ids.nbytes


# exact weighted Jaccard top 10 from the sparse table
def sparse_search(X, q_counts, ids, k=TOP):
    m = X @ query_vector(q_counts)                          # shared (type, level) pairs, 0 .. 25
    m = m.astype(np.float64)
    scores = m / (2 * N_NEIGHBORS - m)                      # = (m/25) / (2 - m/25)
    best = top10(scores, ids, k)
    return ids[best], scores[best], len(ids)


# 1. Checks

# check sparse and dense exact search agree on random data
def self_check():
    rng = np.random.default_rng(3)
    for n_types in [3, 10, 50, 200]:
        counts = np.zeros((60, n_types), dtype=np.uint8)
        for i in range(60):
            counts[i] = np.bincount(rng.integers(0, min(n_types, 6), size=N_NEIGHBORS), minlength=n_types)
        X = expand(counts)
        assert X.shape == (60, n_types * LEVELS)
        assert np.all(np.diff(X.indptr) == N_NEIGHBORS), 'every row must have exactly 25 ones'
        assert np.array_equal(X.toarray().reshape(60, n_types, LEVELS).sum(axis=2), counts)
        q = counts[0]
        want = np.minimum(counts, q).sum(axis=1)
        assert np.array_equal(X @ query_vector(q), want), 'X @ q must be the sum of minimums'
    # ties go to the smaller ID
    counts = np.array([[25, 0], [25, 0], [24, 1], [25, 0]], dtype=np.uint8)
    ids = np.array([40, 7, 3, 9])
    got_ids, got_scores, _ = sparse_search(expand(counts), np.array([25, 0]), ids, k=3)
    assert got_ids.tolist() == [7, 9, 40] and got_scores.tolist() == [1.0, 1.0, 1.0]
    # a known value: counts (23, 2, 0) and (23, 1, 1) share 23 + 1 = 24 of 25 -> 24 / (50 - 24)
    a = np.zeros((1, 3), dtype=np.uint8)
    a[0] = [23, 2, 0]
    b = np.array([23, 1, 1])
    assert sparse_search(expand(a), b, np.array([1]), k=1)[1][0] == 24 / 26
    print('Self-check passed: every row has exactly 25 ones, X @ q is the sum of minimums at T = 3 to 200, '
          'ties go to the smaller ID, and a worked example gives 24/26.')


# check sparse and dense exact search agree on one dataset
def prove(n_types, data_dir):
    data = load_dataset(data_dir)
    if data['n_types'] != n_types:
        raise SystemExit('STOP: ' + data_dir + ' has ' + str(data['n_types']) + ' types, expected ' + str(n_types))
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts['val']
    sums = index['counts'].sum(axis=1, dtype=np.float64)
    X = expand(index['counts'])
    dense_ms = []
    sparse_ms = []
    for i in range(len(queries['ids'])):
        q = queries['counts'][i]
        start = time.perf_counter()
        d_ids, d_scores, _ = exact_weighted_search(q, index, sums)
        dense_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        s_ids, s_scores, _ = sparse_search(X, q, index['ids'])
        sparse_ms.append((time.perf_counter() - start) * 1000)
        if d_ids.tolist() != s_ids.tolist() or d_scores.tolist() != s_scores.tolist():
            raise SystemExit(f'STOP: T = {n_types}, val query {int(queries["ids"][i])}: sparse gives '
                             f'{s_ids.tolist()} {s_scores.tolist()}, dense gives {d_ids.tolist()} '
                             f'{d_scores.tolist()}')
    dense_bytes = index['counts'].nbytes + sums.nbytes + index['ids'].nbytes
    return {'n_types': n_types, 'n_queries': len(queries['ids']), 'n_index': len(index['ids']),
            'dense_ms': float(np.median(dense_ms)), 'sparse_ms': float(np.median(sparse_ms)),
            'dense_bytes': dense_bytes, 'sparse_bytes': index_bytes(X, index['ids'])}


# run the checks and save what they print
def main():
    save_output(PROJECT + '/results/synthetic_types/sparse_exact_check.txt')
    self_check()
    out = []
    for n_types, data_dir in PROOF_DATASETS.items():
        out.append(prove(n_types, data_dir))
    print('Proof passed: sparse and dense exact search give identical top-10 IDs and scores on every val query:')
    for r in out:
        print(f"  T = {r['n_types']:3d}: {r['n_queries']} queries, {r['n_index']} in the index; median ms "
              f"dense {r['dense_ms']:.2f}, sparse {r['sparse_ms']:.2f}; index MB dense "
              f"{r['dense_bytes'] / 1e6:.2f}, sparse {r['sparse_bytes'] / 1e6:.2f}")
    print()
    print('Summary: the sparse 0/1 (type, level) search is exact. It found the same top 10, with the same '
          'scores and the same tie order, as the dense search at T = 10, 50 and 200 (10K seed 0, val). '
          'Times above are a rough look from one plain loop, not the timed comparison.')


if __name__ == '__main__':
    main()
