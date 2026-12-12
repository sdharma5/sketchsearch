"""Sai's LSH index (as in lsh.py), with the shared functions that work for any number of cell types.
Used by the banding, costs and many-cell-types modules."""

# How it works
# Cut each signature into b chunks of r numbers, put each chunk in a bucket, and
# re-score only the neighborhoods that share a bucket.
#
# Every function below is copied unchanged from Sai's original notebook.
# Do not edit them here.

from .shared_any import top10, weighted_jaccard_many


# Sai's code, from Sai's original notebook section 7.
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


# Sai's code, from Sai's original notebook section 7.
def index_size(buckets_list, r, index, index_sums):
    size = 0
    for buckets in buckets_list:
        for key in buckets:
            size += r * 8                     # the chunk itself
            size += len(buckets[key]) * 8     # the positions stored in it
    size += index['counts'].nbytes + index_sums.nbytes + index['ids'].nbytes
    return size


# Sai's code, from Sai's original notebook section 8.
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
