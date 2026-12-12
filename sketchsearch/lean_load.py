"""Shaker's part: read a large dataset a block of rows at a time, to save memory.
Used by the many-cell-types modules."""

# How it works
# load_dataset in shared_any.py reads profiles.npy as float64 and makes several more
# float64 tables of the same size. At 140000 x 200 that is about 1.34 GB.
# lean_load gives the same answer while reading
# profiles.npy one block of rows at a time:
#   - the same checks as load_dataset (a table with at least 1 column, every
#     value a multiple of 1/25, every row adds up to 1, IDs unique), with the
#     same ERROR messages, each printed at most once, in the same order
#   - with_counts=True: data['counts'] as uint8, the same numbers load_dataset
#     gives (1 byte per cell: 28 MB at 140000 x 200)
#   - with_counts=False: data['counts'] is None and only ids, samples and regions
#     are kept. make_split uses nothing else.
# The file is read with plain file reads, not a memory map, so its pages are not
# kept in the memory of the process.
#
# shared_any.py and make_split are not changed. gen_types.py hands this loader to
# make_split for one call; types_suite.py uses it in place of load_dataset.

import os

import numpy as np

from .shared_any import N_NEIGHBORS

CHUNK_CELLS = 1_000_000       # about 8 MB of float64 per block, as in minhash_any.py


# shape, fortran order and dtype of an open .npy file; leaves f at the first data byte
def read_npy_header(f):
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(f)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(f)
    raise ValueError('unknown .npy version ' + str(version))


# yields (first row, block of rows) from profiles.npy, a few rows at a time
def profile_blocks(path, chunk_cells=CHUNK_CELLS):
    f = open(path, 'rb')
    try:
        shape, fortran, dtype = read_npy_header(f)
        if fortran:
            raise ValueError(path + ' is stored column by column; lean_load needs row order')
        if len(shape) != 2 or shape[1] < 1:
            yield shape, None
            return
        n_rows, n_types = shape
        step = max(1, chunk_cells // n_types)
        yield shape, None                                  # the shape comes first
        for start in range(0, n_rows, step):
            rows = min(step, n_rows - start)
            buf = f.read(rows * n_types * dtype.itemsize)
            if len(buf) != rows * n_types * dtype.itemsize:
                raise ValueError(path + ' is shorter than its header says')
            yield start, np.frombuffer(buf, dtype=dtype).reshape(rows, n_types)
    finally:
        f.close()


# read a dataset a block of rows at a time; same answer as load_dataset
def lean_load(data_dir, with_counts=True, chunk_cells=CHUNK_CELLS):
    blocks = profile_blocks(data_dir + '/profiles.npy', chunk_cells)
    shape, _ = next(blocks)
    if len(shape) != 2 or shape[1] < 1:
        print('ERROR: profiles must be a table with at least 1 column')
        raise SystemExit('STOP: lean_load reads only 2-D profile tables; ' + data_dir + ' has shape ' +
                         str(shape))
    counts_all = np.zeros(shape, dtype=np.uint8) if with_counts else None
    all_multiples = True
    all_add_up = True
    for start, profiles in blocks:
        # the same steps as load_dataset, on this block of rows only
        counts = np.rint(profiles * N_NEIGHBORS)
        if all_multiples and not np.allclose(profiles * N_NEIGHBORS, counts, atol=1e-6):
            all_multiples = False
        if all_add_up and not np.all(counts.sum(axis=1) == N_NEIGHBORS):
            all_add_up = False
        if with_counts:
            counts_all[start:start + len(counts)] = counts.astype(np.uint8)
    if not all_multiples:
        print('ERROR: profiles are not multiples of 1/25')
    if not all_add_up:
        print('ERROR: every profile must add up to 1')

    data = {}
    data['n_types'] = int(shape[1])
    data['counts'] = counts_all
    data['ids'] = np.load(data_dir + '/ids.npy').astype(np.int64)
    data['samples'] = np.load(data_dir + '/samples.npy')
    data['regions'] = None
    if os.path.exists(data_dir + '/regions.npy'):
        data['regions'] = np.load(data_dir + '/regions.npy')

    if len(set(data['ids'].tolist())) != len(data['ids']):
        print('ERROR: ids are not unique')
    return data


# None if lean_load gave what load_dataset gave, else the first key that differs
def same_as_team(lean, team, with_counts=True):
    keys = ['n_types', 'ids', 'samples', 'regions'] + (['counts'] if with_counts else [])
    for key in keys:
        a, b = lean[key], team[key]
        if key == 'n_types':
            if a != b:
                return key
        elif a is None or b is None:
            if not (a is None and b is None):
                return key
        elif a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            return key
    if not with_counts and lean['counts'] is not None:
        return 'counts (should be None)'
    return None


# tiny datasets in a temporary folder: lean_load against the team's load_dataset,
# with blocks of 2 rows so the last block is short, on good and on broken profiles
def self_check_lean():
    import contextlib
    import io
    import tempfile
    from .shared_any import load_dataset
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as folder:
        counts = rng.multinomial(N_NEIGHBORS, [0.5, 0.3, 0.2], size=7)
        np.save(folder + '/ids.npy', np.arange(7)[::-1].astype(np.int64))
        np.save(folder + '/samples.npy', np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int64))
        np.save(folder + '/regions.npy', np.array([4, 3, 2, 1, 0, 1, 2], dtype=np.int64))
        cases = {'good': counts / N_NEIGHBORS,
                 'not multiples of 1/25': counts / N_NEIGHBORS + np.where(np.arange(7)[:, None] == 6, 0.01, 0),
                 'rows not adding to 1': np.vstack([counts[:6], [[1, 0, 0]]]) / N_NEIGHBORS * 1.0}
        for name, profiles in cases.items():
            np.save(folder + '/profiles.npy', profiles.astype(np.float64))
            out_team, out_lean, out_short = io.StringIO(), io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_team):
                team = load_dataset(folder)
            with contextlib.redirect_stdout(out_lean):
                lean = lean_load(folder, chunk_cells=2 * 3)
            with contextlib.redirect_stdout(out_short):
                short = lean_load(folder, with_counts=False, chunk_cells=2 * 3)
            assert same_as_team(lean, team) is None, name + ': ' + str(same_as_team(lean, team))
            assert same_as_team(short, team, with_counts=False) is None, name
            assert out_lean.getvalue() == out_team.getvalue() == out_short.getvalue(), \
                name + ': ERROR messages differ: ' + repr(out_team.getvalue()) + ' vs ' + repr(out_lean.getvalue())
            assert (name == 'good') == (out_team.getvalue() == ''), name
    print('Self-check passed: lean_load gives the same counts, IDs, samples, regions and ERROR messages as '
          'load_dataset on tiny good and broken datasets, read 2 rows at a time.')
