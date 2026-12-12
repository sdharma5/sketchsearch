"""Shaker's weighted and binary MinHash and the signature scan (as in minhash.py), for any number of cell types.
Used by the costs and many-cell-types modules."""

# How it works
# Every function below is copied unchanged from Shaker's original notebook.
# Do not edit them here.
#
# This version changed only what assumed 10 cell types:
#   - HASH (tables made once for 10 types) is replaced by hash_for(T), which
#     makes the seed-42 tables for the number of types T in the data.
#   - weighted_minhash and binary_minhash sign the rows in chunks, so the
#     temporary arrays stay small at 100000 rows and T = 200. Each row is signed
#     exactly as before, so the signatures are the same.
#   - binary_minhash stores the winning type number as uint8 (int8 holds only
#     up to 127, so types 128 and up were saved wrong; uint8 holds 0 to 255,
#     enough for T = 200, and still takes 1 byte per position).
# Each changed piece is marked "Changed for more than 10 cell types".

import numpy as np

from .shared_any import K_MAX, SEED, top10


# Shaker's code, from Shaker's original notebook section 4.
def make_hash_parameters(n_types, k_max, seed):
    rng = np.random.RandomState(seed)
    params = {}
    params['r'] = rng.gamma(2.0, 1.0, size=(k_max, n_types))
    params['c'] = rng.gamma(2.0, 1.0, size=(k_max, n_types))
    params['beta'] = rng.uniform(0.0, 1.0, size=(k_max, n_types))
    params['binary_u'] = rng.uniform(0.0, 1.0, size=(k_max, n_types))
    return params


# Changed for more than 10 cell types: the hash numbers every signature uses (seed 42),
# sized by the number of types T in the data. Made once per T and kept.
# At T = 10 these are the same tables as the old HASH.
_HASH_BY_TYPES = {}


# the seed-42 hash tables for T cell types, made once per T
def hash_for(n_types):
    n_types = int(n_types)
    if n_types not in _HASH_BY_TYPES:
        _HASH_BY_TYPES[n_types] = make_hash_parameters(n_types, K_MAX, SEED)
    return _HASH_BY_TYPES[n_types]


# Changed for more than 10 cell types: rows are signed in chunks of about this many table
# cells (rows x types), so each temporary array is about 8 MB at most.
SIGN_CHUNK_CELLS = 1_000_000


# how many rows go in one signing chunk
def chunk_rows(n_types):
    return max(1, SIGN_CHUNK_CELLS // int(n_types))


# the tables must have one column per type and at least k rows
def check_hash_size(profiles, hash_params, k):
    n_types = hash_params['r'].shape[1]
    if profiles.ndim != 2 or profiles.shape[1] != n_types:
        raise ValueError('profiles have ' + str(profiles.shape[-1]) + ' types but the hash tables have ' +
                         str(n_types) + '; use hash_for(T) with the T of the data')
    if k > hash_params['r'].shape[0]:
        raise ValueError('k = ' + str(k) + ' is longer than the hash tables (' +
                         str(hash_params['r'].shape[0]) + ')')


# Shaker's constant, from Shaker's original notebook section 5.
TWO_TO_32 = 2 ** 32


# Shaker's code, from Shaker's original notebook section 5.
def pack_pair(best_type, best_t):
    best_type = np.asarray(best_type, dtype=np.int64)
    best_t = np.asarray(best_t, dtype=np.int64)
    return best_type * TWO_TO_32 + np.mod(best_t, TWO_TO_32)    # mod makes negative t positive


# Shaker's code, from Shaker's original notebook section 5.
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


# Changed for more than 10 cell types: signs the rows chunk by chunk with the team's
# code below (weighted_minhash_block), so the temporaries stay small.
def weighted_minhash(profiles, hash_params, k):
    check_hash_size(profiles, hash_params, k)
    signatures = np.zeros((profiles.shape[0], k), dtype=np.int64)
    step = chunk_rows(profiles.shape[1])
    for start in range(0, profiles.shape[0], step):
        stop = min(start + step, profiles.shape[0])
        signatures[start:stop] = weighted_minhash_block(profiles[start:stop], hash_params, k)
    return signatures


# Shaker's code, from Shaker's original notebook section 5 (it was called
# weighted_minhash there; renamed here, body unchanged).
def weighted_minhash_block(profiles, hash_params, k):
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


# Changed for more than 10 cell types: the largest number of types a uint8 type number can hold.
MAX_BINARY_TYPES = 256


# Changed for more than 10 cell types: signs the rows chunk by chunk with the team's
# code below (binary_minhash_block), so the temporaries stay small.
def binary_minhash(profiles, hash_params, k):
    check_hash_size(profiles, hash_params, k)
    if profiles.shape[1] > MAX_BINARY_TYPES:
        raise ValueError('binary signatures store type numbers as uint8, so T can be at most ' +
                         str(MAX_BINARY_TYPES) + ' (got ' + str(profiles.shape[1]) + ')')
    signatures = np.zeros((profiles.shape[0], k), dtype=np.uint8)
    step = chunk_rows(profiles.shape[1])
    for start in range(0, profiles.shape[0], step):
        stop = min(start + step, profiles.shape[0])
        signatures[start:stop] = binary_minhash_block(profiles[start:stop], hash_params, k)
    return signatures


# Shaker's code, from Shaker's original notebook section 6 (it was called
# binary_minhash there; renamed here).
# Changed for more than 10 cell types: type numbers are stored as uint8, not int8.
def binary_minhash_block(profiles, hash_params, k):
    n_rows = profiles.shape[0]
    signatures = np.zeros((n_rows, k), dtype=np.uint8)
    present = profiles > 0
    for i in range(k):
        u = hash_params['binary_u'][i]
        values = np.where(present, u, np.inf)               # absent types get infinity
        signatures[:, i] = np.argmin(values, axis=1)        # present type with the smallest u
    return signatures


# Shaker's code, from Shaker's original notebook section 10.
def signature_scan(q_sig, index_sigs, index_ids):
    estimated = (index_sigs == q_sig).sum(axis=1) / index_sigs.shape[1]
    best = top10(estimated, index_ids)
    return index_ids[best], estimated[best], len(index_ids)
