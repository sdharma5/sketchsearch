"""Yash's shared functions: loading data, the split, exact search, timing,
grading and saving results. Every other part of the project uses these."""
# settings these functions use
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


# 4. Load a dataset
# The team stores fractions (count / 25). We turn them back into whole-number counts for searching. Weighted Jaccard is the same either way, but with counts, two equal scores are exactly equal, so the tie rule (smaller ID wins) always works.
#
# `list_datasets` finds every dataset folder, and `seed_and_noise` reads the seed and noise level out of a folder name like `n10000_seed0_noise5`.
# read one dataset folder and turn the fractions back into counts out of 25
def load_dataset(data_dir):
    profiles = np.load(data_dir + '/profiles.npy')
    counts = np.rint(profiles * N_NEIGHBORS)

    # check the file is what we expect
    if profiles.shape[1] != N_TYPES:
        print('ERROR: profiles must have', N_TYPES, 'columns')
    if not np.allclose(profiles * N_NEIGHBORS, counts, atol=1e-6):
        print('ERROR: profiles are not multiples of 1/25')
    if not np.all(counts.sum(axis=1) == N_NEIGHBORS):
        print('ERROR: every profile must add up to 1')

    data = {}
    data['counts'] = counts.astype(np.uint8)
    data['ids'] = np.load(data_dir + '/ids.npy').astype(np.int64)
    data['samples'] = np.load(data_dir + '/samples.npy')
    data['regions'] = None
    if os.path.exists(data_dir + '/regions.npy'):
        data['regions'] = np.load(data_dir + '/regions.npy')

    if len(set(data['ids'].tolist())) != len(data['ids']):
        print('ERROR: ids are not unique')
    return data

# names of all the dataset folders that have a profiles.npy
def list_datasets(data_folder):
    # every folder inside data_folder that has a profiles.npy
    names = []
    for name in sorted(os.listdir(data_folder)):
        if os.path.exists(data_folder + '/' + name + '/profiles.npy'):
            names.append(name)
    return names

# get the seed and the noise level out of a folder name
def seed_and_noise(name):
    # n10000_seed0 -> ('0', '0'),  n10000_seed0_noise5 -> ('0', '5')
    seed = ''
    noise = ''
    for piece in name.split('_'):
        if piece.startswith('seed'):
            seed = piece[4:]
            noise = '0'
        if piece.startswith('noise'):
            noise = piece[5:]
    return seed, noise


# 5. Split by sample (made once, never changed)
# Every tissue sample goes entirely to index, validation, or test. The file also lists exactly which profiles are the queries, so all four of us use the same ones.
#
# It refuses to overwrite an existing `split.json`, because the split must not change after anyone has tuned on it.
# split the samples into index / val / test once and save it as split.json
def make_split(data_dir, seed, n_queries=N_QUERIES, n_val_samples=None, n_test_samples=None):
    path = data_dir + '/split.json'
    if os.path.exists(path):
        print('split.json already exists, not changing it:', path)
        return load_split(data_dir)

    data = load_dataset(data_dir)
    rng = np.random.default_rng(seed)
    samples = np.unique(data['samples'])
    n_s = len(samples)

    n_val = n_val_samples
    if n_val is None:
        n_val = max(1, round(0.1 * n_s))      # default: 10% of samples
    n_test = n_test_samples
    if n_test is None:
        n_test = max(1, round(0.1 * n_s))
    if n_val + n_test >= n_s:
        print('ERROR: only', n_s, 'samples, not enough left for the index')

    # shuffle the samples: first ones go to val, next ones to test, the rest to the index
    order = rng.permutation(n_s)
    val_samples = np.sort(samples[order[:n_val]])
    test_samples = np.sort(samples[order[n_val:n_val + n_test]])
    index_samples = np.sort(samples[order[n_val + n_test:]])

    # pick up to 200 query ids from the samples in this group
    def pick_queries(group):
        pool = np.sort(data['ids'][np.isin(data['samples'], group)])
        take = min(n_queries, len(pool))       # if there are fewer than 200, use all of them
        return np.sort(rng.choice(pool, size=take, replace=False))

    val_q = pick_queries(val_samples)
    test_q = pick_queries(test_samples)

    split = {
        'version': 1,
        'seed': int(seed),
        'n_queries_requested': int(n_queries),
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'index_samples': index_samples.tolist(),
        'val_samples': val_samples.tolist(),
        'test_samples': test_samples.tolist(),
        'val_query_ids': val_q.tolist(),
        'test_query_ids': test_q.tolist(),
    }
    f = open(path, 'x')        # 'x' means: fail instead of overwriting
    json.dump(split, f, indent=1)
    f.close()
    return split

# read split.json back in
def load_split(data_dir):
    f = open(data_dir + '/split.json', 'r')
    split = json.load(f)
    f.close()
    return split


# 7. Pull out index / validation / test
# - index = every profile from an index sample
# - val / test = exactly the query IDs listed in `split.json`, sorted by ID
#
# Then check that no two groups share a sample or an ID. That's what makes self-matches impossible.
# take the same rows out of every array in the dataset
def pick_rows(data, rows):
    part = {}
    part['rows'] = rows                      # row numbers in the data files (fingerprint files use the same order)
    part['counts'] = data['counts'][rows]
    part['ids'] = data['ids'][rows]
    part['samples'] = data['samples'][rows]
    part['regions'] = None
    if data['regions'] is not None:
        part['regions'] = data['regions'][rows]
    return part

# use split.json to make the index, val and test parts
def apply_split(data, split):
    parts = {}
    index_rows = np.flatnonzero(np.isin(data['samples'], split['index_samples']))
    parts['index'] = pick_rows(data, index_rows)

    for name in ['val', 'test']:
        wanted = np.array(split[name + '_query_ids'], dtype=np.int64)
        rows = np.flatnonzero(np.isin(data['ids'], wanted))
        if len(rows) != len(wanted):
            print('ERROR: split.json lists', name, 'query IDs that are not in the data')
        rows = rows[np.argsort(data['ids'][rows])]          # sort queries by ID
        parts[name] = pick_rows(data, rows)

    # no two groups may share an ID or a sample
    # make sure the three parts never share a sample or an id
    names = ['index', 'val', 'test']
    for a in range(3):
        for b in range(a + 1, 3):
            A = parts[names[a]]
            B = parts[names[b]]
            if len(set(A['ids'].tolist()) & set(B['ids'].tolist())) > 0:
                print('ERROR:', names[a], 'and', names[b], 'share IDs')
            if len(set(A['samples'].tolist()) & set(B['samples'].tolist())) > 0:
                print('ERROR:', names[a], 'and', names[b], 'share samples')
    return parts


# 8. Exact weighted Jaccard search
# Weighted Jaccard = sum of the smaller values / sum of the bigger values.
#
# Shortcut: since min + max = a + b, the sum of the bigger values equals (sum of p) + (sum of q) - (sum of the smaller values). So only the "smaller" sum needs computing, and the row sums are saved once.
#
# Ranking rule: higher score first, then smaller ID. `top10` is the one place this rule lives, so everyone should reuse it.
BLOCK = 16384   # rows scanned at a time, so temporary arrays stay small

# weighted jaccard of one query against a lot of rows, done in blocks so memory stays small
def weighted_jaccard_many(q, many, many_sums=None):
    # similarity of one query (10 counts) to every row of `many`
    if many_sums is None:
        many_sums = many.sum(axis=1, dtype=np.float64)
    q_sum = float(q.sum())
    scores = np.zeros(len(many))
    for start in range(0, len(many), BLOCK):
        stop = min(start + BLOCK, len(many))
        mins = np.minimum(many[start:stop], q).sum(axis=1, dtype=np.float64)
        maxs = many_sums[start:stop] + q_sum - mins
        np.divide(mins, maxs, out=scores[start:stop], where=maxs > 0)   # two empty profiles score 0
    return scores

# positions of the best k scores, ties go to the smaller id
def top10(scores, ids, k=TOP):
    # positions of the k best: highest score first, then smallest ID
    order = np.lexsort((ids, -scores))                     # sort by -score, ties by id
    return order[:k]

# score every row in the index and keep the top 10
def exact_weighted_search(q, index, index_sums):
    scores = weighted_jaccard_many(q, index['counts'], index_sums)
    best = top10(scores, index['ids'])
    return index['ids'][best], scores[best], len(index['ids'])   # ids, scores, n_candidates


# 9. Exact binary bitset search
# Binary only cares which cell types are present, not how many. Each profile becomes one number whose bit d is 1 if type d is present. With 10 types, every profile fits in one number.
#
# - shared types = count the 1s in (A AND B)
# - all types = (types in A) + (types in B) - shared types
#
# `ONES[x]` is a lookup table: how many 1s are in the number x.
#
# This is the answer key for Shaker's binary MinHash. Its scores are not comparable with weighted scores.
# lookup table: how many 1 bits each number up to 2^10 has
ONES = np.array([bin(x).count('1') for x in range(2 ** N_TYPES)])

# turn each count row into one number where bit d is on if type d is there
def to_bits(counts):
    bits = np.zeros(len(counts), dtype=np.int64)
    for d in range(counts.shape[1]):
        bits += (counts[:, d] > 0) * (2 ** d)
    return bits

# binary jaccard using the bit numbers
def binary_jaccard_many(q_bits, many_bits, many_sizes=None):
    # many_sizes = how many types each row has; saved once, like the row sums above
    if many_sizes is None:
        many_sizes = ONES[many_bits].astype(np.float64)
    shared = ONES[many_bits & q_bits].astype(np.float64)
    total = many_sizes + ONES[q_bits] - shared
    scores = np.zeros(len(many_bits))
    np.divide(shared, total, out=scores, where=total > 0)  # two empty sets score 0
    return scores

# exact top 10 by binary jaccard
def exact_binary_search(q_bits, index_bits, index_sizes, index_ids):
    scores = binary_jaccard_many(q_bits, index_bits, index_sizes)
    best = top10(scores, index_ids)
    return index_ids[best], scores[best], len(index_ids)


# 10. Timing and memory
# - Query time: time one query at a time, after 5 untimed warm-up queries. Building the index is timed separately.
# - Index size: bytes of the arrays a method keeps to answer queries.
# - Peak query memory: the most extra memory used while answering 20 queries.
# run every query one at a time and time each one
def run_queries(search, query_ids, warmup=5):
    # search(i) answers query number i and returns (ids, scores, n_candidates)
    for i in range(min(warmup, len(query_ids))):
        search(i)

    results = []
    for i in range(len(query_ids)):
        start = time.perf_counter()
        ids, scores, n_cand = search(i)
        ms = (time.perf_counter() - start) * 1000
        results.append({
            'query_id': int(query_ids[i]),
            'result_ids': [int(x) for x in ids],
            'scores': [float(s) for s in scores],
            'n_candidates': int(n_cand),
            'time_ms': ms,
        })
    return results

# most extra memory used while answering n queries
def peak_memory(search, n=20):
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    for i in range(n):
        search(i)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return max(peak - before, 0)


# 11. Results file (the team format)
# One row per method and query:
#
# `method, query_id, result_ids, scores, n_candidates, time_ms`
#
# - IDs and scores are separated by `;`
# - scores are written in full, so reading them back gives the same numbers
# - fewer than 10 values means fewer results were found. Never pad, never fall back to a full scan.
# write one row per method and query to a csv
def save_results(path, results_by_method):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, 'w', newline='')
    writer = csv.writer(f)
    writer.writerow(['method', 'query_id', 'result_ids', 'scores', 'n_candidates', 'time_ms'])
    for method in results_by_method:
        for r in results_by_method[method]:
            id_text = ';'.join(str(x) for x in r['result_ids'])
            score_text = ';'.join(repr(s) for s in r['scores'])
            writer.writerow([method, r['query_id'], id_text, score_text,
                             r['n_candidates'], repr(r['time_ms'])])
    f.close()

# read one method's rows back from a results csv
def load_results(path, method):
    f = open(path, 'r', newline='')
    reader = csv.DictReader(f)
    results = []
    for row in reader:
        if row['method'] != method:
            continue
        ids = []
        for x in row['result_ids'].split(';'):
            if x != '':
                ids.append(int(x))
        scores = []
        for x in row['scores'].split(';'):
            if x != '':
                scores.append(float(x))
        results.append({'query_id': int(row['query_id']), 'result_ids': ids, 'scores': scores,
                        'n_candidates': int(row['n_candidates']), 'time_ms': float(row['time_ms'])})
    f.close()
    return results

# catch broken result lists: too long, repeats, or the query itself
def check_results(results, k=TOP):
    # a result list must not repeat an ID or contain the query itself
    for r in results:
        if len(r['result_ids']) > k:
            print('ERROR: query', r['query_id'], 'has more than', k, 'results')
        if len(set(r['result_ids'])) != len(r['result_ids']):
            print('ERROR: query', r['query_id'], 'has duplicate results')
        if r['query_id'] in r['result_ids']:
            print('ERROR: query', r['query_id'], 'matched itself')


# 12. Grading a method against the answer key
# For each query, with R = the exact top 10 and A = what the method returned:
#
# - recall_id: how many of A's IDs are in R, / 10
# - recall_score: how many of A have an exact score >= the 10th-best exact score, / 10. Equally-similar items count as correct, so a tie broken differently isn't punished.
# - score_loss: (sum of R's scores - sum of A's exact scores) / 10. A missing result counts as 0.
# - missing: empty result slots
# - region_agreement: share of A from the same planted region as the query, measured separately from recall
#
# Methods that rank by estimated scores (signature scans) must be re-scored exactly first, with `exact_scores_for`.
# exact scores for the ids a method returned (needed when the method only estimates scores)
def exact_scores_for(results, query_counts, index, kind='weighted'):
    # exact similarity between each query and each item it was given
    row_of_id = {}
    for row in range(len(index['ids'])):
        row_of_id[int(index['ids'][row])] = row
    index_bits = to_bits(index['counts'])

    all_scores = []
    for i in range(len(results)):
        rows = []
        for x in results[i]['result_ids']:
            rows.append(row_of_id[x])
        if len(rows) == 0:
            all_scores.append([])
            continue
        if kind == 'weighted':
            s = weighted_jaccard_many(query_counts[i], index['counts'][rows])
        else:
            s = binary_jaccard_many(to_bits(query_counts[i:i + 1])[0], index_bits[rows])
        all_scores.append([float(x) for x in s])
    return all_scores

# grade a method against the answer key, one dict per query
def evaluate(reference, results, exact_scores=None):
    # exact_scores can be left out when the method's own scores are already exact
    if exact_scores is None:
        exact_scores = []
        for r in results:
            exact_scores.append(r['scores'])

    per_query = []
    for i in range(len(reference)):
        ref = reference[i]
        got = results[i]
        if ref['query_id'] != got['query_id']:
            print('ERROR: reference and results are for different queries')
        n_ref = len(ref['result_ids'])
        n_got = len(got['result_ids'])
        if n_ref == 0:
            per_query.append(None)
            continue

        shared = len(set(ref['result_ids']) & set(got['result_ids']))
        # anything at least as good as the 10th best exact score counts as correct
        threshold = min(ref['scores'])
        good = 0
        for s in exact_scores[i]:
            if s >= threshold:
                good += 1

        per_query.append({
            'recall_id': shared / n_ref,
            'recall_score': min(good, n_ref) / n_ref,
            'score_loss': (sum(ref['scores']) - sum(exact_scores[i])) / n_ref,
            'n_returned': n_got,
            'missing': max(n_ref - n_got, 0),
        })
    return per_query

# share of returned neighbors that are in the same planted region as the query
def region_agreement(results, query_regions, index):
    region_of = {}
    for row in range(len(index['ids'])):
        region_of[int(index['ids'][row])] = int(index['regions'][row])
    agree = []
    for i in range(len(results)):
        ids = results[i]['result_ids']
        if len(ids) == 0:
            agree.append(None)
            continue
        same = 0
        for x in ids:
            if region_of[x] == int(query_regions[i]):
                same += 1
        agree.append(same / len(ids))
    return agree


# 13. One summary row per method
# These are the columns of the shared results table. A column a method can't provide is left empty, never made up.
# columns of the team summary table
SUMMARY_COLUMNS = [
    'data_source', 'dataset', 'split', 'n_index', 'n_features', 'seed', 'noise_pct',
    'method', 'config', 'reference', 'k', 'n_queries',
    'recall_id_mean', 'recall_score_mean', 'score_loss_mean',
    'n_returned_mean', 'missing_total', 'queries_with_missing',
    'region_agreement_mean',
    'query_ms_median', 'query_ms_p95', 'candidate_fraction_mean',
    'build_s', 'index_bytes', 'peak_query_bytes',
]

# average that skips None values
def mean_skip_none(values):
    good = []
    for v in values:
        if v is not None:
            good.append(v)
    if len(good) == 0:
        return ''
    return sum(good) / len(good)

# turn the per query numbers into one summary row
def summarize(per_query, results, n_index, agree=None):
    times = []
    fractions = []
    for r in results:
        times.append(r['time_ms'])
        fractions.append(r['n_candidates'] / n_index)

    recall_id = []
    recall_score = []
    loss = []
    n_returned = []
    missing = []
    for p in per_query:
        if p is None:
            continue
        recall_id.append(p['recall_id'])
        recall_score.append(p['recall_score'])
        loss.append(p['score_loss'])
        n_returned.append(p['n_returned'])
        missing.append(p['missing'])

    row = {
        'n_queries': len(results),
        'recall_id_mean': mean_skip_none(recall_id),
        'recall_score_mean': mean_skip_none(recall_score),
        'score_loss_mean': mean_skip_none(loss),
        'n_returned_mean': mean_skip_none(n_returned),
        'missing_total': sum(missing),
        'queries_with_missing': sum(1 for m in missing if m > 0),
        'query_ms_median': float(np.median(times)),
        'query_ms_p95': float(np.percentile(times, 95)),
        'candidate_fraction_mean': sum(fractions) / len(fractions),
    }
    if agree is not None:
        row['region_agreement_mean'] = mean_skip_none(agree)
    return row

# save summary rows with the team columns
def write_summary(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, restval='')
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    f.close()


def self_check():
    # quick check that both similarity functions give the right answer
    print(weighted_jaccard_many(np.array([2, 2, 0]), np.array([[2, 1, 1]])))   # should be 0.6
    print(binary_jaccard_many(to_bits(np.array([[2, 2, 0]]))[0], to_bits(np.array([[2, 1, 1]]))))   # should be 2/3
