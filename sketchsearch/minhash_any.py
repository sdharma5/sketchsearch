"""Shaker's weighted and binary MinHash and the signature scan (minhash.py), for any number of cell types.
Used by the costs and many-cell-types modules."""

# How it works
# The hash tables, the slow check version, the signature scan and the weighted
# MinHash of each row are imported from minhash.py unchanged. Only what assumed
# 10 cell types is new here:
#   - HASH (tables made once for 10 types) is replaced by hash_for(T), which
#     makes the seed-42 tables for the number of types T in the data.
#   - weighted_minhash and binary_minhash sign the rows in chunks, so the
#     temporary arrays stay small at 100000 rows and T = 200. Each chunk is signed
#     with the code of minhash.py, so the signatures are the same.
#   - binary_minhash stores the winning type number as uint8 (int8 holds only
#     up to 127, so types 128 and up were saved wrong; uint8 holds 0 to 255,
#     enough for T = 200, and still takes 1 byte per position).
# Each changed piece is marked "Changed for more than 10 cell types".

import numpy as np

from . import minhash as team_minhash
from .minhash import K_MAX, SEED, TWO_TO_32, icws_slow, make_hash_parameters, pack_pair, signature_scan  # noqa: F401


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


# Changed for more than 10 cell types: signs the rows chunk by chunk with the weighted_minhash
# of minhash.py, so the temporaries stay small.
def weighted_minhash(profiles, hash_params, k):
    check_hash_size(profiles, hash_params, k)
    signatures = np.zeros((profiles.shape[0], k), dtype=np.int64)
    step = chunk_rows(profiles.shape[1])
    for start in range(0, profiles.shape[0], step):
        stop = min(start + step, profiles.shape[0])
        signatures[start:stop] = team_minhash.weighted_minhash(profiles[start:stop], hash_params, k)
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
