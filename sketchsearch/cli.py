"""Run our neighborhood search on your own cells from the terminal.

Input: a csv with one row per cell. Needed columns: x, y, cell_type.
Optional columns: cell_id (defaults to the row number) and sample (defaults to one sample).

Each cell gets a profile: the fraction of each cell type among its nearest neighbors
in the same sample. Then for each query cell we find the most similar profiles
(weighted Jaccard) with the method you pick.

Examples
  sketchsearch cells.csv -o neighbors.csv
  sketchsearch cells.csv --method lsh --query-samples tissue3 -o neighbors.csv
  sketchsearch cells.csv --method exact --query-ids my_cells.txt -o neighbors.csv
  sketchsearch cells.csv --save-profiles profiles.csv --no-search
"""
import argparse
import contextlib
import csv
import io
import os
import sys
import tempfile
import time
import types

import numpy as np

METHODS = ['exact', 'lsh', 'wmh_scan', 'binary_minhash', 'kdtree', 'kmeans', 'faiss', 'hnsw']


def load_modules():
    # the project files make folders and print things when they are imported,
    # so point them at a throwaway folder and hide what they print
    os.environ['SKETCHSEARCH_FOLDER'] = tempfile.mkdtemp(prefix='sketchsearch_')
    os.environ.setdefault('SKETCHSEARCH_DATA_SOURCE', 'synthetic')
    # tissues.py imports simspace at the top, but we only need neighbor_counts from it
    try:
        import simspace  # noqa: F401
    except ImportError:
        empty = types.ModuleType('simspace')
        empty.spatial = types.ModuleType('simspace.spatial')
        sys.modules['simspace'] = empty
        sys.modules['simspace.spatial'] = empty.spatial
    with contextlib.redirect_stdout(io.StringIO()):
        from . import shared, tissues, minhash, lsh, comparison
    return shared, tissues, minhash, lsh, comparison


def read_cells(path):
    # read the csv into arrays, cell types become numbers 0, 1, 2, ...
    f = open(path, newline='')
    reader = csv.DictReader(f)
    cols = reader.fieldnames or []
    for need in ['x', 'y', 'cell_type']:
        if need not in cols:
            sys.exit('ERROR: ' + path + ' needs a column called ' + need + ' (it has: ' + ', '.join(cols) + ')')
    cell_id, sample, x, y, label = [], [], [], [], []
    for n, row in enumerate(reader):
        cell_id.append(row['cell_id'] if 'cell_id' in cols else str(n))
        sample.append(row['sample'] if 'sample' in cols else 'sample0')
        x.append(float(row['x']))
        y.append(float(row['y']))
        label.append(row['cell_type'])
    f.close()
    if len(set(cell_id)) != len(cell_id):
        sys.exit('ERROR: cell_id values are not unique')
    type_names = sorted(set(label))
    type_of = {name: d for d, name in enumerate(type_names)}
    cells = {
        'cell_id': np.array(cell_id, dtype=object),
        'sample': np.array(sample),
        'x': np.array(x),
        'y': np.array(y),
        'type': np.array([type_of[t] for t in label], dtype=np.int64),
        'type_names': type_names,
    }
    return cells


def save_profiles(path, cells, counts, keep, n_neighbors):
    # one row per cell: id, sample, then the fraction of each type
    f = open(path, 'w', newline='')
    w = csv.writer(f)
    w.writerow(['cell_id', 'sample'] + cells['type_names'])
    for i in np.flatnonzero(keep):
        w.writerow([cells['cell_id'][i], cells['sample'][i]] + [repr(float(c) / n_neighbors) for c in counts[i]])
    f.close()


def build_method(name, a, mods, idx, idx_rows, profiles, n_types):
    """Build the method and return search(q_row) -> (positions in idx, method scores)."""
    shared, tissues, minhash, lsh, comparison = mods
    sums = idx['counts'].sum(axis=1, dtype=np.float64)
    pos_of_id = {int(v): p for p, v in enumerate(idx['ids'])}

    def to_positions(ids):
        return [pos_of_id[int(v)] for v in ids]

    if name == 'exact':
        def search(q):
            ids, scores, n = shared.exact_weighted_search(profiles['counts'][q], idx, sums)
            return to_positions(ids), list(scores)
        return search

    if name in ('lsh', 'wmh_scan', 'binary_minhash'):
        # like shaker.ipynb: make the hash numbers for K = 128 (or more) and use the first K,
        # so K = 32 and 64 are the first columns of K = 128
        hash_params = minhash.make_hash_parameters(n_types, max(a.K, minhash.K_MAX), a.seed)
        if name == 'binary_minhash':
            sigs = minhash.binary_minhash(profiles['fractions'], hash_params, a.K)
        else:
            sigs = minhash.weighted_minhash(profiles['fractions'], hash_params, a.K)
        idx_sigs = sigs[idx_rows]

        if name == 'lsh':
            if a.bands * a.rows != a.K:
                sys.exit('ERROR: bands x rows has to equal K (' + str(a.bands) + ' x ' + str(a.rows) + ' != ' + str(a.K) + ')')
            buckets = lsh.build_index(idx_sigs.tolist(), a.bands, a.rows)
            all_sigs = sigs.tolist()

            def search(q):
                ids, scores, n = lsh.lsh_search(buckets, all_sigs[q], profiles['counts'][q], a.bands, a.rows, idx, sums)
                return to_positions(ids), list(scores)
            return search

        def search(q):
            ids, scores, n = minhash.signature_scan(sigs[q], idx_sigs, idx['ids'])
            return to_positions(ids), list(scores)
        return search

    # k-d tree, k-means, faiss and hnsw search the profiles, then re-score exactly like comparison.py
    comparison.N_TYPES = n_types
    comparison.N_CANDIDATES = max(a.candidates, a.top + 1)
    comparison.N_CLUSTERS = a.clusters
    comparison.SEED = a.seed
    idx_profiles = idx['counts'] / a.neighbors
    if name == 'kdtree':
        built, size = comparison.build_kdtree(idx_profiles)
        get = comparison.kdtree_candidates
    elif name == 'kmeans':
        built, size = comparison.build_kmeans(idx_profiles)
        get = comparison.kmeans_candidates
    elif name == 'faiss':
        if not comparison.HAVE_FAISS:
            sys.exit('ERROR: --method faiss needs faiss-cpu (pip install faiss-cpu)')
        built, size = comparison.build_faiss(idx_profiles)
        get = comparison.faiss_candidates
    else:
        if not comparison.HAVE_HNSW:
            sys.exit('ERROR: --method hnsw needs hnswlib (pip install hnswlib)')
        built, size = comparison.build_hnsw(idx_profiles)
        get = comparison.hnsw_candidates

    def search(q):
        ids, scores, n = comparison.rerank(get(built, profiles['fractions'][q]), profiles['counts'][q], idx, sums)
        return to_positions(ids), list(scores)
    return search


def main(argv=None):
    p = argparse.ArgumentParser(prog='sketchsearch', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cells', help='csv with columns x, y, cell_type (and optionally cell_id, sample)')
    p.add_argument('-o', '--output', default='neighbors.csv', help='where to save the results (default neighbors.csv)')
    p.add_argument('--method', default='exact', choices=METHODS, help='search method (default exact)')
    p.add_argument('--neighbors', type=int, default=25, help='cells in each neighborhood (default 25)')
    p.add_argument('--top', type=int, default=10, help='how many similar cells to return per query (default 10)')
    p.add_argument('--query-samples', nargs='+', default=None,
                   help='use the cells of these samples as queries and search the other samples')
    p.add_argument('--query-ids', default=None,
                   help='text file with one cell_id per line to use as queries; with --query-samples, only the listed '
                        'cells of those samples are queries and the other samples are searched')
    p.add_argument('--K', type=int, default=64, help='signature length for lsh / wmh_scan / binary_minhash (default 64)')
    p.add_argument('--bands', type=int, default=8, help='LSH bands (default 8)')
    p.add_argument('--rows', type=int, default=8, help='LSH rows per band (default 8), bands x rows = K')
    p.add_argument('--candidates', type=int, default=50, help='candidates for kdtree / faiss / hnsw before re-scoring (default 50)')
    p.add_argument('--clusters', type=int, default=9, help='clusters for kmeans (default 9)')
    p.add_argument('--seed', type=int, default=42, help='random seed for the hash functions (default 42)')
    p.add_argument('--save-profiles', default=None, help='also save every cell\'s profile to this csv')
    p.add_argument('--no-search', action='store_true', help='only make the profiles, skip the search')
    a = p.parse_args(argv)

    mods = load_modules()
    shared, tissues, minhash, lsh, comparison = mods

    # 1. read the cells
    cells = read_cells(a.cells)
    n_types = len(cells['type_names'])
    print('read', len(cells['x']), 'cells,', n_types, 'cell types,', len(set(cells['sample'].tolist())), 'samples')

    # 2. make the profiles with neighbor_counts from tissues.py, using our number of types and neighbors
    tissues.N_TYPES = n_types
    tissues.N_NEIGHBORS = a.neighbors
    start = time.perf_counter()
    counts, keep = tissues.neighbor_counts(cells['x'], cells['y'], cells['type'], cells['sample'])
    print('profiles took', round(time.perf_counter() - start, 2), 's')
    if not keep.all():
        print('note:', int((~keep).sum()), 'cells are in samples with', a.neighbors, 'or fewer cells and were left out')
    if a.save_profiles:
        save_profiles(a.save_profiles, cells, counts, keep, a.neighbors)
        print('saved profiles to', a.save_profiles)
    if a.no_search:
        return

    # ids for searching are row numbers, so ties go to the cell that comes first in the file
    rows = np.flatnonzero(keep)
    profiles = {'counts': counts, 'fractions': counts / a.neighbors}

    # 3. pick the queries and the index
    if a.query_samples:
        in_query_samples = np.isin(cells['sample'], a.query_samples) & keep
        if not in_query_samples.any():
            sys.exit('ERROR: no cells in samples ' + ', '.join(a.query_samples))
        is_query = in_query_samples
        if a.query_ids:
            # both given: only the listed cells are queries, and the other samples are searched
            wanted = set(l.strip() for l in open(a.query_ids) if l.strip())
            is_query = in_query_samples & np.isin(cells['cell_id'], list(wanted))
            if not is_query.any():
                sys.exit('ERROR: none of the query ids are in samples ' + ', '.join(a.query_samples))
            if is_query.sum() < len(wanted):
                print('note:', len(wanted) - int(is_query.sum()), 'query ids were not found in those samples (or were left out)')
        q_rows = np.flatnonzero(is_query)
        idx_rows = np.flatnonzero(keep & ~in_query_samples)
    elif a.query_ids:
        wanted = set(l.strip() for l in open(a.query_ids) if l.strip())
        q_rows = np.array([i for i in rows if cells['cell_id'][i] in wanted], dtype=np.int64)
        if len(q_rows) < len(wanted):
            print('note:', len(wanted) - len(q_rows), 'query ids were not found (or were left out)')
        idx_rows = rows
    else:
        q_rows = rows
        idx_rows = rows
    if len(idx_rows) == 0:
        sys.exit('ERROR: nothing left to search')
    idx = {'counts': counts[idx_rows], 'ids': idx_rows.astype(np.int64)}
    print(len(q_rows), 'queries,', len(idx_rows), 'cells to search, method', a.method)

    # 4. build the method, asking for one extra result in case the query finds itself
    shared.top10.__defaults__ = (a.top + 1,)
    start = time.perf_counter()
    search = build_method(a.method, a, mods, idx, idx_rows, profiles, n_types)
    print('build took', round(time.perf_counter() - start, 2), 's')

    # 5. search every query and save the results
    out = open(a.output, 'w', newline='')
    w = csv.writer(out)
    w.writerow(['query_id', 'query_sample', 'rank', 'neighbor_id', 'neighbor_sample', 'score', 'method_score'])
    times = []
    short = 0
    for q in q_rows:
        start = time.perf_counter()
        positions, method_scores = search(q)
        times.append((time.perf_counter() - start) * 1000)
        found = [(pos, s) for pos, s in zip(positions, method_scores) if idx_rows[pos] != q][:a.top]
        if len(found) < a.top:
            short += 1
        if len(found) == 0:
            continue
        # exact weighted Jaccard for what came back, so every method reports the same kind of score
        exact = shared.weighted_jaccard_many(counts[q], idx['counts'][[pos for pos, s in found]])
        for rank, ((pos, s), e) in enumerate(zip(found, exact), start=1):
            r = idx_rows[pos]
            w.writerow([cells['cell_id'][q], cells['sample'][q], rank, cells['cell_id'][r],
                        cells['sample'][r], repr(float(e)), repr(float(s))])
    out.close()
    print('median query', round(float(np.median(times)), 3), 'ms')
    if short:
        print('note:', short, 'queries got fewer than', a.top, 'results')
    print('saved', a.output)


if __name__ == '__main__':
    main()
