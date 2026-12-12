"""Sai's FAISS and k-d tree search with exact re-scoring (as in comparison.py), for any number of cell types.
Used by the many-cell-types modules."""

# How it works
# Copied from Sai's comparison notebook, sections 2, 4 and 6, with the
# same settings: 50 candidates; FAISS IndexIVFFlat with nlist = sqrt(n) clusters,
# an IndexFlatL2 quantizer and nprobe 8, on one thread; sklearn KDTree with its
# default settings. Both find candidates by normal (Euclidean) distance on the
# profiles; weighted Jaccard comes in only at the re-scoring step.
#
# Changed for more cell types, and nothing else:
#   - the notebook's N_TYPES (fixed at 10) is replaced by the number of columns
#     of the profiles (T), in build_faiss. Each changed line is marked.
#   - build_faiss and build_kdtree give back only the built thing. The notebook
#     also gave back a size; under the shared cost rule the size is counted by
#     faiss_bytes and kdtree_bytes below instead, which count the same parts.

import numpy as np

from .shared_any import top10, weighted_jaccard_many

try:
    import faiss
    faiss.omp_set_num_threads(1)       # one thread, same as everyone else (as in the notebook)
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False

from sklearn.neighbors import KDTree

# Sai's settings, from Sai's comparison notebook section 2.
N_CANDIDATES = 50   # for k-d tree, HNSW, FAISS
FAISS_NPROBE = 8    # clusters FAISS looks in per query


# Sai's code, from Sai's comparison notebook section 4.
def rerank(cand_rows, q_counts, index, index_sums):
    if len(cand_rows) == 0:
        return [], [], 0
    cand = np.unique(np.asarray(cand_rows, dtype=np.int64))
    scores = weighted_jaccard_many(q_counts, index['counts'][cand], index_sums[cand])
    best = top10(scores, index['ids'][cand])
    return index['ids'][cand[best]], scores[best], len(cand)


# Sai's code, from Sai's comparison notebook section 6 (size line moved to kdtree_bytes).
def build_kdtree(profiles):
    tree = KDTree(profiles)
    return tree


# the notebook's size: every array the tree keeps (the profiles it was built on included)
def kdtree_bytes(tree):
    size = 0
    for a in tree.get_arrays():
        size += np.asarray(a).nbytes
    return size


# Sai's code, from Sai's comparison notebook section 6.
def kdtree_candidates(tree, q_profile):
    dist, rows = tree.query(q_profile.reshape(1, -1), k=min(N_CANDIDATES, tree.data.shape[0]))
    return rows[0]


# Sai's code, from Sai's comparison notebook section 6 (size line moved to faiss_bytes).
def build_faiss(profiles):
    x = np.ascontiguousarray(profiles.astype(np.float32))
    n_types = x.shape[1]                           # changed for more cell types: T from the data, not N_TYPES
    nlist = max(1, int(np.sqrt(len(x))))           # number of FAISS clusters
    quantizer = faiss.IndexFlatL2(n_types)         # changed for more cell types: n_types
    ivf = faiss.IndexIVFFlat(quantizer, n_types, nlist)   # changed for more cell types: n_types
    ivf.train(x)
    ivf.add(x)
    ivf.nprobe = FAISS_NPROBE
    return {'ivf': ivf, 'quantizer': quantizer}


# the notebook's size: each stored vector (T float32 numbers) and its 8-byte
# ID, plus the cluster centres (nlist x T float32 numbers)
def faiss_bytes(built):
    ivf = built['ivf']
    return ivf.ntotal * (ivf.d * 4 + 8) + ivf.nlist * ivf.d * 4


# Sai's code, from Sai's comparison notebook section 6.
def faiss_candidates(built, q_profile):
    q = np.ascontiguousarray(q_profile.reshape(1, -1).astype(np.float32))
    dist, rows = built['ivf'].search(q, N_CANDIDATES)
    rows = rows[0]
    return rows[rows >= 0]                          # -1 means nothing found
