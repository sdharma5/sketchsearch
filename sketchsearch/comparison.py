"""Comparing search methods: exact, LSH, k-means, k-d tree, HNSW and FAISS, all graded
the same way. HNSW and FAISS only run if hnswlib / faiss-cpu are installed."""

from . import config
from .shared import *

FOLDER = config.FOLDER


# 2. Settings
# - `LSH_K`, `LSH_B`, `LSH_R`: the setting picked in my LSH notebook.
# - `N_CANDIDATES`: how many neighbors the k-d tree, HNSW and FAISS fetch before exact re-scoring. More = better recall, slower.
# - `N_CLUSTERS = 9`: same number of neighborhood types as Schurch et al. 2020.
# - Only clean datasets by default. Set `INCLUDE_NOISE = True` to also run the noisy ones.
import numpy as np
import json
import csv
import os
import time
import tracemalloc
from sklearn.neighbors import KDTree
from sklearn.cluster import KMeans

DATA_SOURCE = config.DATA_SOURCE   # 'synthetic' or 'real', set in config.py
SPLIT = config.SPLIT   # 'val' while tuning, 'test' only at the end, set in config.py
INCLUDE_NOISE = False

N_TYPES = 10
N_NEIGHBORS = 25
TOP = 10
N_QUERIES = 200
SEED = 42

LSH_K = 64          # from sai.ipynb section 12
LSH_B = 8
LSH_R = 8
N_CANDIDATES = 50   # for k-d tree, HNSW, FAISS
N_CLUSTERS = 9      # k-means, like Schurch et al.
HNSW_M = 16
HNSW_EF = 100       # search width, has to be >= N_CANDIDATES
FAISS_NPROBE = 8    # clusters FAISS looks in per query

DATA_FOLDERS = {'synthetic': FOLDER + '/data',            # simulated tissues
                'real': FOLDER + '/data/real'}
DATA_FOLDER = DATA_FOLDERS[DATA_SOURCE]
RESULTS = FOLDER + '/results/' + DATA_SOURCE
OUT_FOLDER = RESULTS + '/comparison'
os.makedirs(OUT_FOLDER, exist_ok=True)

# use hnswlib and faiss only if they are installed
try:
    import hnswlib
    HAVE_HNSW = True
except ImportError:
    HAVE_HNSW = False
    print('hnswlib not installed, skipping HNSW')
try:
    import faiss
    faiss.omp_set_num_threads(1)       # one thread, same as everyone else
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False
    print('faiss not installed, skipping FAISS')


# 4. Re-scoring candidates
# Every method except the exact scan first finds a set of candidate rows, then they all finish the same way: exact weighted Jaccard on the candidates and Yash's `top10`. So the scores are exact and every method is graded the same.
# exact weighted jaccard on the candidates then the top 10, every method finishes this way
def rerank(cand_rows, q_counts, index, index_sums):
    if len(cand_rows) == 0:
        return [], [], 0
    cand = np.unique(np.asarray(cand_rows, dtype=np.int64))
    scores = weighted_jaccard_many(q_counts, index['counts'][cand], index_sums[cand])
    best = top10(scores, index['ids'][cand])
    return index['ids'][cand[best]], scores[best], len(cand)


# 5. LSH (copied from my LSH notebook)
# Same `build_index` and bucket lookup as `sai.ipynb`, using Shaker's weighted signatures.
# same LSH buckets as in lsh.py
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

# rows that share at least one bucket with the query
def lsh_candidates(buckets_list, q_sig, b, r):
    candidates = set()
    for j in range(b):
        key = tuple(q_sig[j * r:(j + 1) * r])
        if key in buckets_list[j]:
            for pos in buckets_list[j][key]:
                candidates.add(pos)
    return sorted(candidates)

# size of the buckets in bytes
def lsh_bytes(buckets_list, r):
    size = 0
    for buckets in buckets_list:
        for key in buckets:
            size += r * 8 + len(buckets[key]) * 8
    return size


# 6. The other methods
# - k-means lookup: fit 9 clusters on the index profiles. A query goes to its closest cluster center, and every neighborhood in that cluster is a candidate. This is how the standard niche analysis would answer the question.
# - k-d tree, HNSW and FAISS search by normal (Euclidean) distance on the profiles, since that is what they support. Weighted Jaccard only comes in at the re-scoring step. LSH is the only one that searches by weighted Jaccard directly.
#
# Each `build_...` returns the built thing and its size in bytes. Sizes don't include the counts and IDs used for re-scoring, those get added for everyone in section 7.
# k-means with 9 clusters, a cluster's rows are the candidates
def build_kmeans(profiles):
    km = KMeans(n_clusters=N_CLUSTERS, n_init=3, random_state=SEED)
    labels = km.fit_predict(profiles)
    members = []
    for c in range(N_CLUSTERS):
        members.append(np.flatnonzero(labels == c))
    size = km.cluster_centers_.nbytes + labels.astype(np.int64).nbytes
    return {'km': km, 'members': members}, size

# every row in the query's closest cluster
def kmeans_candidates(built, q_profile):
    c = int(built['km'].predict(q_profile.reshape(1, -1))[0])
    return built['members'][c]

# k-d tree on the profiles
def build_kdtree(profiles):
    tree = KDTree(profiles)
    size = 0
    for a in tree.get_arrays():
        size += np.asarray(a).nbytes
    return tree, size

# the 50 closest rows by normal distance
def kdtree_candidates(tree, q_profile):
    dist, rows = tree.query(q_profile.reshape(1, -1), k=min(N_CANDIDATES, tree.data.shape[0]))
    return rows[0]

# hnsw graph on the profiles
def build_hnsw(profiles):
    p = hnswlib.Index(space='l2', dim=N_TYPES)
    p.init_index(max_elements=len(profiles), ef_construction=200, M=HNSW_M, random_seed=SEED)
    p.set_num_threads(1)
    p.add_items(profiles.astype(np.float32), np.arange(len(profiles)))
    p.set_ef(max(HNSW_EF, N_CANDIDATES))
    # rough size: the vectors plus 2*M links per node at the bottom layer
    size = len(profiles) * (N_TYPES * 4 + 2 * HNSW_M * 4 + 8)
    return p, size

# the 50 closest rows from the graph
def hnsw_candidates(p, q_profile):
    k = min(N_CANDIDATES, p.get_current_count())
    labels, dist = p.knn_query(q_profile.reshape(1, -1).astype(np.float32), k=k)
    return labels[0].astype(np.int64)

# faiss inverted file index on the profiles
def build_faiss(profiles):
    x = np.ascontiguousarray(profiles.astype(np.float32))
    nlist = max(1, int(np.sqrt(len(x))))           # number of FAISS clusters
    quantizer = faiss.IndexFlatL2(N_TYPES)
    ivf = faiss.IndexIVFFlat(quantizer, N_TYPES, nlist)
    ivf.train(x)
    ivf.add(x)
    ivf.nprobe = FAISS_NPROBE
    size = len(x) * (N_TYPES * 4 + 8) + nlist * N_TYPES * 4
    return {'ivf': ivf, 'quantizer': quantizer}, size

# the 50 closest rows from faiss
def faiss_candidates(built, q_profile):
    q = np.ascontiguousarray(q_profile.reshape(1, -1).astype(np.float32))
    dist, rows = built['ivf'].search(q, N_CANDIDATES)
    rows = rows[0]
    return rows[rows >= 0]                          # -1 means nothing found


# 7. Run every method on one dataset
# For each method: build (timed), answer all queries one at a time (Yash's `run_queries`), grade against the exact answer key, one summary row.
#
# `index_bytes` = the method's own structure + the counts, row sums and IDs needed for re-scoring. `peak_query_bytes` only sees memory Python allocates, so it misses what hnswlib and FAISS use inside C++.
# build, search and grade every method on one dataset
def compare_dataset(name):
    data_dir = DATA_FOLDER + '/' + name
    data = load_dataset(data_dir)
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts[SPLIT]
    n_index = len(index['ids'])
    index_sums = index['counts'].sum(axis=1, dtype=np.float64)
    index_profiles = index['counts'] / N_NEIGHBORS
    q_profiles = queries['counts'] / N_NEIGHBORS
    rescore_bytes = index['counts'].nbytes + index_sums.nbytes + index['ids'].nbytes
    seed, noise = seed_and_noise(name)

    sig_path = data_dir + '/signatures_K' + str(LSH_K) + '.npy'
    if not os.path.exists(sig_path):
        print('ERROR: no', sig_path, '- run Shaker\'s notebook first')
        return []
    all_sigs = np.load(sig_path)
    index_sigs = all_sigs[index['rows']].tolist()
    query_sigs = all_sigs[queries['rows']].tolist()

    def exact(i):
        return exact_weighted_search(queries['counts'][i], index, index_sums)
    reference = run_queries(exact, queries['ids'])

    # list of (name, settings, build function, candidate function)
    methods = []
    methods.append(('exact_weighted', 'block_size=16384', lambda: (None, 0), None))
    methods.append(('lsh_rerank', 'K=' + str(LSH_K) + ',b=' + str(LSH_B) + ',r=' + str(LSH_R),
                    lambda: build_lsh(), lambda built, i: lsh_candidates(built, query_sigs[i], LSH_B, LSH_R)))
    methods.append(('kmeans_lookup', 'clusters=' + str(N_CLUSTERS),
                    lambda: build_kmeans(index_profiles), lambda built, i: kmeans_candidates(built, q_profiles[i])))
    methods.append(('kdtree_rerank', 'candidates=' + str(N_CANDIDATES),
                    lambda: build_kdtree(index_profiles), lambda built, i: kdtree_candidates(built, q_profiles[i])))
    if HAVE_HNSW:
        methods.append(('hnsw_rerank', 'M=' + str(HNSW_M) + ',ef=' + str(HNSW_EF) + ',candidates=' + str(N_CANDIDATES),
                        lambda: build_hnsw(index_profiles), lambda built, i: hnsw_candidates(built, q_profiles[i])))
    if HAVE_FAISS:
        methods.append(('faiss_ivf_rerank', 'nprobe=' + str(FAISS_NPROBE) + ',candidates=' + str(N_CANDIDATES),
                        lambda: build_faiss(index_profiles), lambda built, i: faiss_candidates(built, q_profiles[i])))

    def build_lsh():
        buckets_list = build_index(index_sigs, LSH_B, LSH_R)
        return buckets_list, lsh_bytes(buckets_list, LSH_R)

    rows = []
    all_results = {}
    # time the build, run the queries, grade, one summary row per method
    for method, config, build, candidates in methods:
        start = time.perf_counter()
        built, size = build()
        build_s = time.perf_counter() - start

        if candidates is None:
            search = exact
        else:
            def search(i, built=built, candidates=candidates):
                return rerank(candidates(built, i), queries['counts'][i], index, index_sums)

        if method == 'exact_weighted':
            results = reference
        else:
            results = run_queries(search, queries['ids'])
        check_results(results)
        all_results[method] = results

        agree = None
        if index['regions'] is not None:
            agree = region_agreement(results, queries['regions'], index)
        row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': SPLIT,
               'n_index': n_index, 'n_features': N_TYPES, 'seed': seed, 'noise_pct': noise, 'k': TOP,
               'method': method, 'config': config, 'reference': 'exact_weighted',
               'build_s': build_s, 'index_bytes': size + rescore_bytes,
               'peak_query_bytes': peak_memory(search, min(20, len(queries['ids'])))}
        row.update(summarize(evaluate(reference, results), results, n_index, agree))
        rows.append(row)

    save_results(OUT_FOLDER + '/' + name + '_' + SPLIT + '.csv', all_results)
    return rows


def run():
    # 8. Run everything
    # Saves `results/<source>/comparison/summary_<split>.csv` in Yash's format.
    # which datasets to run (clean only unless INCLUDE_NOISE)
    names = []
    for name in list_datasets(DATA_FOLDER):
        seed, noise = seed_and_noise(name)
        if noise == '0' or INCLUDE_NOISE:
            names.append(name)

    # run every method on every dataset
    summary_rows = []
    for name in names:
        start = time.perf_counter()
        new_rows = compare_dataset(name)
        summary_rows.extend(new_rows)
        print(name, 'done in', round(time.perf_counter() - start, 1), 's')
        for row in new_rows:
            print(f"   {row['method']:17s} recall_score={row['recall_score_mean']:.3f}  recall_id={row['recall_id_mean']:.3f}  "
                  f"checked={row['candidate_fraction_mean']:.4f}  median={row['query_ms_median']:.3f} ms  "
                  f"build={row['build_s']:.2f} s  size={row['index_bytes'] / 1e6:.2f} MB")
        write_summary(OUT_FOLDER + '/summary_' + SPLIT + '.csv', summary_rows)
    print('saved', OUT_FOLDER + '/summary_' + SPLIT + '.csv')

    # 9. Results table
    # Mean over seeds for each method and size. Speedup = exact scan's median time / this method's median time.
    # average over seeds and work out the speedup vs exact
    METHOD_ORDER = ['exact_weighted', 'lsh_rerank', 'kmeans_lookup', 'kdtree_rerank', 'hnsw_rerank', 'faiss_ivf_rerank']
    NAMES = {'exact_weighted': 'Exact scan', 'lsh_rerank': 'LSH + rerank', 'kmeans_lookup': 'k-means lookup',
             'kdtree_rerank': 'k-d tree + rerank', 'hnsw_rerank': 'HNSW + rerank', 'faiss_ivf_rerank': 'FAISS IVF + rerank'}
    METRICS = ['recall_score_mean', 'recall_id_mean', 'region_agreement_mean', 'query_ms_median',
               'candidate_fraction_mean', 'build_s', 'index_bytes']

    groups = {}
    for r in summary_rows:
        key = (r['method'], r['n_index'])
        if key not in groups:
            groups[key] = {}
            for m in METRICS:
                groups[key][m] = []
        for m in METRICS:
            if r.get(m, '') != '':
                groups[key][m].append(float(r[m]))

    def mean_of(key, m):
        v = groups[key][m]
        return sum(v) / len(v)

    sizes = sorted(set(k[1] for k in groups))
    table_rows = []
    for n in sizes:
        print('n_index =', n)
        exact_ms = mean_of(('exact_weighted', n), 'query_ms_median')
        for method in METHOD_ORDER:
            key = (method, n)
            if key not in groups:
                continue
            ms = mean_of(key, 'query_ms_median')
            line = {'n_index': n, 'method': method, 'speedup': exact_ms / ms}
            for m in METRICS:
                line[m] = mean_of(key, m)
            table_rows.append(line)
            print(f"   {NAMES[method]:20s} recall={line['recall_score_mean']:.3f}  region={line['region_agreement_mean']:.3f}  "
                  f"median={ms:7.3f} ms  speedup={line['speedup']:5.1f}x  checked={line['candidate_fraction_mean']:.4f}  "
                  f"build={line['build_s']:6.2f} s  size={line['index_bytes'] / 1e6:6.2f} MB")
        print()

    # save the table
    f = open(OUT_FOLDER + '/comparison_table_' + SPLIT + '.csv', 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=['n_index', 'method', 'speedup'] + METRICS)
    writer.writeheader()
    for line in table_rows:
        writer.writerow(line)
    f.close()

    # 10. Plots
    # 1. Accuracy vs speed at the biggest size. Top left is best.
    # 2. Query time vs index size, one line per method.
    # 3. Recall vs index size.
    # 4. Memory vs index size.
    # plots
    import matplotlib.pyplot as plt

    biggest = max(sizes)
    plt.figure(figsize=(7, 5))
    for method in METHOD_ORDER:
        key = (method, biggest)
        if key not in groups:
            continue
        x = mean_of(key, 'query_ms_median')
        y = mean_of(key, 'recall_score_mean')
        plt.scatter([x], [y], s=80)
        plt.annotate(NAMES[method], (x, y), textcoords='offset points', xytext=(6, 4), fontsize=9)
    plt.xscale('log')
    plt.xlabel('median query time (ms)')
    plt.ylabel('recall@10 (by score)')
    plt.title('Accuracy vs speed, n = ' + str(biggest) + ' [' + DATA_SOURCE + ', ' + SPLIT + ']')
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_FOLDER + '/recall_vs_time.png', dpi=150)
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for method in METHOD_ORDER:
        x = []
        t = []
        rec = []
        mem = []
        for n in sizes:
            key = (method, n)
            if key in groups:
                x.append(n)
                t.append(mean_of(key, 'query_ms_median'))
                rec.append(mean_of(key, 'recall_score_mean'))
                mem.append(mean_of(key, 'index_bytes'))
        ax[0].plot(x, t, 'o-', label=NAMES[method])
        ax[1].plot(x, rec, 'o-', label=NAMES[method])
        ax[2].plot(x, mem, 'o-', label=NAMES[method])
    ax[0].set_ylabel('median query time (ms)')
    ax[0].set_yscale('log')
    ax[1].set_ylabel('recall@10 (by score)')
    ax[1].set_ylim(0, 1.05)
    ax[2].set_ylabel('index size (bytes)')
    ax[2].set_yscale('log')
    for a in ax:
        a.set_xscale('log')
        a.set_xlabel('profiles in the index')
        a.grid(True, alpha=0.3)
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_FOLDER + '/methods_vs_size.png', dpi=150)
    plt.show()
