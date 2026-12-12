"""Yash's shared functions (shared.py) for any number of cell types.
Used by the settings, costs and many-cell-types modules."""

# How it works
# Everything that works for any number of types T is imported from shared.py
# unchanged. Only the functions below are new, because shared.py assumes 10 types:
#   - load_dataset reads T from the data (data['n_types']) instead of N_TYPES = 10.
#   - to_bits stores each profile as ceil(T / 64) uint64 words instead of one int64,
#     because the ONES lookup table of shared.py has 2 ** T entries.
#   - binary_jaccard_many counts shared bits with a popcount over those words,
#     and the new bit_sizes gives the number of types in each row.
#   - exact_binary_search and exact_scores_for are the same code as in shared.py,
#     but they have to call the to_bits and binary_jaccard_many of this file.
# Each changed function is marked "Changed for more than 10 cell types". At T = 10 the
# answers are the same as before (checked by the costs step, which compares its rows with the team results).

import os

import numpy as np

from . import config
from .shared import (BLOCK, N_NEIGHBORS, N_QUERIES, N_QUERY_SAMPLES, SUMMARY_COLUMNS, TOP,  # noqa: F401
                     apply_split, check_results, evaluate, exact_weighted_search, list_datasets,
                     load_results, load_split, make_split, mean_skip_none, peak_memory, pick_rows,
                     region_agreement, run_queries, save_results, seed_and_noise, summarize, top10,
                     weighted_jaccard_many, write_summary)

PROJECT = os.path.abspath(config.FOLDER)    # the project folder (data/ and results/), set in config.py
DATA_FOLDER = PROJECT + '/data'


# Yash's code, from Yash's original notebook section 4.
# Changed for more than 10 cell types: the number of types T is read from the data
# (the columns of profiles.npy) instead of being fixed at 10.
def load_dataset(data_dir):
    profiles = np.load(data_dir + '/profiles.npy')
    counts = np.rint(profiles * N_NEIGHBORS)

    # check the file is what we expect
    if profiles.ndim != 2 or profiles.shape[1] < 1:
        print('ERROR: profiles must be a table with at least 1 column')
    if not np.allclose(profiles * N_NEIGHBORS, counts, atol=1e-6):
        print('ERROR: profiles are not multiples of 1/25')
    if not np.all(counts.sum(axis=1) == N_NEIGHBORS):
        print('ERROR: every profile must add up to 1')

    data = {}
    data['n_types'] = int(profiles.shape[1])   # T, the number of cell types
    data['counts'] = counts.astype(np.uint8)
    data['ids'] = np.load(data_dir + '/ids.npy').astype(np.int64)
    data['samples'] = np.load(data_dir + '/samples.npy')
    data['regions'] = None
    if os.path.exists(data_dir + '/regions.npy'):
        data['regions'] = np.load(data_dir + '/regions.npy')

    if len(set(data['ids'].tolist())) != len(data['ids']):
        print('ERROR: ids are not unique')
    return data


# Changed for more than 10 cell types: bits per word of a bit set.
WORD_BITS = 64


# Yash's code, from Yash's original notebook section 9.
# Changed for more than 10 cell types: one int64 holds only 63 types, so each profile is
# now ceil(T / 64) uint64 words. Bit d % 64 of word d // 64 is set when type d
# is present. The result is a table with one row per profile.
def to_bits(counts):
    counts = np.asarray(counts)
    n_types = counts.shape[1]
    n_words = max(1, -(-n_types // WORD_BITS))                   # ceil(T / 64), at least 1
    present = np.zeros((len(counts), n_words * WORD_BITS), dtype=bool)
    present[:, :n_types] = counts > 0
    # packbits with little bit order puts type 8j + b in bit b of byte j; reading
    # 8 bytes as one little-endian uint64 then puts type d in bit d % 64 of word d // 64
    packed = np.packbits(present, axis=1, bitorder='little')
    return np.ascontiguousarray(packed).view('<u8').astype(np.uint64)


# New, for more than 10 cell types: how many types each row of bits has, with a
# popcount over the words. This replaces the ONES lookup table (2 ** T entries).
def bit_sizes(bits):
    return np.bitwise_count(bits).sum(axis=-1, dtype=np.int64)


# Yash's code, from Yash's original notebook section 9.
# Changed for more than 10 cell types: popcount over uint64 words instead of the ONES table.
def binary_jaccard_many(q_bits, many_bits, many_sizes=None):
    # many_sizes = how many types each row has; saved once, like the row sums above
    if many_sizes is None:
        many_sizes = bit_sizes(many_bits).astype(np.float64)
    shared = bit_sizes(many_bits & q_bits).astype(np.float64)
    total = many_sizes + float(bit_sizes(q_bits)) - shared
    scores = np.zeros(len(many_bits))
    np.divide(shared, total, out=scores, where=total > 0)  # two empty sets score 0
    return scores


# Yash's code, from Yash's original notebook section 9 (as in shared.py; here it uses the
# binary_jaccard_many above).
def exact_binary_search(q_bits, index_bits, index_sizes, index_ids):
    scores = binary_jaccard_many(q_bits, index_bits, index_sizes)
    best = top10(scores, index_ids)
    return index_ids[best], scores[best], len(index_ids)


# Yash's code, from Yash's original notebook section 12 (as in shared.py; here it uses the
# to_bits and binary_jaccard_many above).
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
