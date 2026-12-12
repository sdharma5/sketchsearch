"""Shaker's part: simulated tissues with 50 and 200 cell types.
main() makes them with the team's tissue code (SimSpace), at 10,000 or 100,000 neighborhoods."""

# How it works
# The tissue code is a copy of the team's original tissue notebook
# (sections 2 to 9), with the number of types as a setting. SimSpace 0.4.2 is
# used as installed. The notebook itself is never run or changed.
#
# One part is replaced: the team's region formula. The team gives region g the
# favored types (2g + i) % N_TYPES, which at N_TYPES above 10 only ever reaches
# types 0 to 10. Here the team's 10-type tables are made exactly as before, and
# then each of the 10 original ("parent") types is split into S = T / 10
# subtypes:
#
#   How SimSpace uses theta: theta[g] is a T x T interaction table for region g.
#   For each grid spot, SimSpace adds up theta[g][k, type of neighbor] over the
#   24 neighbors for every candidate type k, divides by the largest of these
#   sums, multiplies by phi (5) and picks k with softmax chances. So theta is
#   an interaction table, not a list of composition weights.
#
#   The split in that form: subtype s of parent p is type p * S + s. Its row and
#   column are copies of the parent's, so it keeps all of the parent's region
#   structure. In region g its row also gets a constant
#       bias = (THETA_FAVORED / PHI) * log(S * w[g, p, s]),
#   where w[g, p] ~ Dirichlet(alpha, ..., alpha) with S entries (alpha = 1 by
#   default). A constant on a row adds 24 * bias to that type's sum, and after
#   SimSpace's rescaling this multiplies the subtype's chance by about S * w.
#   So inside a region, a parent's share is split among its subtypes in the
#   ratio of the weights. (The factor is exact when the cell's largest sum is
#   24 * 0.8, as inside a patch of favored types; elsewhere it is close.)
#   The weights come from numpy default_rng(seed + 1000 * T), drawn region by
#   region and parent by parent, and never touch SimSpace's own random stream.
#   At T = 10, S = 1 and w = 1, so every bias is 0 and the tables are the team's.
#
# Run from the top folder of the repository:
#     python -m sketchsearch.gen_types --prove-t10 [--proof-folder FOLDER]
#         regenerate clean n10000 seed 0 at T = 10 in the scratch folder (or an
#         empty FOLDER) and compare it byte for byte with data/n10000_seed0;
#         saved to results/synthetic_types/t10_regeneration_check.txt
#     python -m sketchsearch.gen_types --types 50 200 --seeds 0 1 2 [--alpha 1.0] [--replace] [--size 10000]
#         make data/synthetic_types/T{T}_n{size}_s{seed}/
#     python -m sketchsearch.gen_types --types 50 200 --seeds 0 1 2 --size 100000
#         the same generator and settings at index size 100K. At 100K:
#         no time limit (a dataset always runs to the end), but if one takes more
#         than 75 minutes, no more seeds of that T are made (that T is single-seed).
#         A run that passes 1.2 GB is killed, recorded, its partial files are moved
#         out of data/, and the next one starts. Each requested dataset gets one row in
#         results/synthetic_types/b2_status.csv; the printout is saved to
#         results/synthetic_types/generation_100k.txt.
#     python -m sketchsearch.gen_types --resave-binary
#         save the binary signatures of every existing dataset in
#         data/synthetic_types again as uint8 (they were int16), after checking
#         the type numbers are the same; log in results/synthetic_types/binary_resave.txt
# Each dataset is made in a child process. The parent watches the time and the
# memory of the whole process tree and adds one row per dataset to
# results/synthetic_types/generation_log.csv.
#
# Lean loader: make_split (shared_any.py, unchanged)
# reads the dataset with load_dataset, which holds about 1.34 GB at 140000 x 200.
# For that one call the child now hands make_split
# lean_load (sketchsearch/lean_load.py) instead: it reads only ids, samples and regions,
# and checks the profiles a block of rows at a time. The split it makes is the
# same (proved in results/synthetic_types/lean_loader_check.txt). The child also
# prints its memory after each step, and how much numpy memory each step after
# the tissues needed (tracemalloc), so the peak of a run can be explained.

import argparse
import csv
import datetime
import json
import math
import os
import subprocess
import sys
import time

import numpy as np


from . import shared_any  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # the folder that holds sketchsearch/
from .shared_any import DATA_FOLDER, K_LIST, PROJECT, SEED, make_split  # noqa: E402
from .lean_load import lean_load, same_as_team, self_check_lean  # noqa: E402

OUT_FOLDER = DATA_FOLDER + '/synthetic_types'
LOG_FOLDER = PROJECT + '/results/synthetic_types'
LOG_PATH = LOG_FOLDER + '/generation_log.csv'
SCRATCH = PROJECT + '/scratch'        # temporary copies, outside data/
PROOF_FOLDER = SCRATCH + '/T10_n10000_s0_regenerated'
PROOF_OUTPUT = LOG_FOLDER + '/t10_regeneration_check.txt'
TEAM_T10 = DATA_FOLDER + '/n10000_seed0'
SIZE = 10000                  # neighborhoods in the index, as in the team's n10000 datasets
BIG_SIZE = 100000             # as in the team's n100000 datasets
SINGLE_SEED_S = 75 * 60       # a 100K dataset slower than this makes its T single-seed
B2_STATUS_PATH = PROJECT + '/results/synthetic_types/b2_status.csv'
B2_STATUS_COLUMNS = ['dataset', 'n_types', 'seed', 'size', 'outcome', 'wall_min', 'peak_tree_mb', 'note',
                     'finished_utc']
N_PARENTS = 10                # the team's 10 cell types
TIME_LIMIT_S = 1800           # stop one 10K dataset after 30 minutes (no time limit at 100K)
MEMORY_LIMIT_BYTES = 1.2e9    # this laptop has little free memory
POLL_S = 0.2
N_QUERIES = 200               # Yash's settings for split.json
N_QUERY_SAMPLES = 2

# the team's tissue settings, unchanged
N_NEIGHBORS = 25
N_SAMPLES = 14
N_NICHES = 5
CONFIG_SEED = 12345
THETA_FAVORED = 0.8
THETA_NOISE = 0.3
THETA_DIAG = 0.6
FAVORED_PER_NICHE = 3
NICHE_THETA_OFFDIAG = -0.2
PHI = 5.0
CELL_SWEEPS = 4
NICHE_SWEEPS = 6
CELL_NEIGHBOR_DISTANCE = 3
NICHE_NEIGHBOR_DISTANCE = 5
JITTER = 0.2
GRID_FACTORS = [1.5, 2.0, 3.0, 5.0]
MIN_GRID_SIDE = 40

LOG_COLUMNS = ['dataset', 'n_types', 'seed', 'dirichlet_alpha', 'n_cells', 'wall_s', 'simspace_s',
               'profiles_s', 'signing_s', 'peak_tree_bytes', 'peak_one_process_bytes', 'n_processes',
               'grid_sides', 'pairs_on_bigger_grid', 'status', 'folder', 'finished_utc']


# print with the time since the start
def say(text):
    print(f'[{time.perf_counter() - START:7.1f} s] {text}', flush=True)


# 1. The team's tissue code (section 3), unchanged, 10 types

# the team's region tables for 10 cell types, exactly as before
def build_team_config():
    rng = np.random.default_rng(CONFIG_SEED)
    thetas = []
    for g in range(N_NICHES):
        T = rng.uniform(-THETA_NOISE, THETA_NOISE, (N_PARENTS, N_PARENTS))
        T = (T + T.T) / 2                          # has to be symmetric
        np.fill_diagonal(T, THETA_DIAG)
        favored = []
        for i in range(FAVORED_PER_NICHE):
            favored.append((2 * g + i) % N_PARENTS)
        for a in favored:
            for b in favored:
                T[a, b] = THETA_FAVORED
        thetas.append(T)
    niche_theta = np.full((N_NICHES, N_NICHES), NICHE_THETA_OFFDIAG)
    np.fill_diagonal(niche_theta, 1.0)
    return thetas, niche_theta


# 2. The subtype split (replaces the team's region formula for T above 10)

# w[g, p] = how parent p's share in region g is split among its S subtypes
def subtype_weights(n_types, seed, alpha):
    S = n_types // N_PARENTS
    rng = np.random.default_rng(seed + 1000 * n_types)     # own stream, not SimSpace's
    w = np.zeros((N_NICHES, N_PARENTS, S))
    for g in range(N_NICHES):
        for p in range(N_PARENTS):
            d = rng.dirichlet(np.full(S, float(alpha)))
            # numpy multiplies by 1 / sum, which can leave a lone weight at
            # 0.9999999999999999; dividing by the sum makes it exactly 1 when S = 1
            w[g, p] = d / d.sum()
    return w


# region tables for T cell types: each of the 10 types split into T / 10 subtypes
def build_config(n_types, seed, alpha):
    if n_types % N_PARENTS != 0:
        raise ValueError('T must be a multiple of 10')
    S = n_types // N_PARENTS
    parent_thetas, niche_theta = build_team_config()
    w = subtype_weights(n_types, seed, alpha)
    parent_of = np.arange(n_types) // S                    # type p * S + s has parent p
    sub_of = np.arange(n_types) % S
    thetas = []
    for g in range(N_NICHES):
        T = parent_thetas[g][np.ix_(parent_of, parent_of)]  # every subtype copies its parent
        bias = (THETA_FAVORED / PHI) * np.log(S * w[g, parent_of, sub_of])
        thetas.append(T + bias[:, None])                   # same constant along the subtype's row
    return thetas, niche_theta, w


# 3. The team's tissue code (sections 4, 5, 7), with n_types as a setting

# one simulated tissue from SimSpace
def simulate_tissue(side, seed, n_types, thetas, niche_theta):
    import simspace as ss
    from simspace import spatial as ss_spatial
    sim = ss.SimSpace(shape=(side, side), num_states=n_types, theta=thetas,
                      num_iterations=CELL_SWEEPS, phi=PHI,
                      neighborhood=ss_spatial.generate_offsets(CELL_NEIGHBOR_DISTANCE, 'manhattan'),
                      random_seed=int(seed))
    sim.initialize()
    sim.create_niche(num_niches=N_NICHES, n_iter=NICHE_SWEEPS, theta_niche=niche_theta,
                     neighborhood=ss_spatial.generate_offsets(NICHE_NEIGHBOR_DISTANCE, 'manhattan'))
    sim.gibbs_sampler()
    sim.perturbation(step=JITTER)                 # this also makes sim.meta
    m = sim.meta
    tissue = {}
    tissue['x'] = m['col'].to_numpy(dtype=float)
    tissue['y'] = m['row'].to_numpy(dtype=float)
    tissue['type'] = m['state'].to_numpy().astype(np.int64)
    tissue['region'] = m['niche'].to_numpy().astype(np.int64)
    return tissue


# delete cells until both tissues of a pair have the same count of every type
def match_composition(tissues, n_each, rng, n_types):
    counts = []
    for t in tissues:
        counts.append(np.bincount(t['type'], minlength=n_types))
    counts = np.array(counts)
    common = counts.min(axis=0)               # the most every tissue can give of each type
    if common.sum() < n_each:
        return None

    # scale the common counts down so they add up to exactly n_each
    exact = common * (n_each / common.sum())
    target = np.floor(exact).astype(int)
    short = n_each - target.sum()
    order = np.argsort(-(exact - target))
    for j in range(short):
        target[order[j]] += 1

    out = []
    for t in tissues:
        keep = []
        for typ in range(n_types):
            rows = np.flatnonzero(t['type'] == typ)
            keep.extend(rng.choice(rows, size=target[typ], replace=False).tolist())
        keep = np.sort(np.array(keep, dtype=np.int64))
        small = {}
        for key in ['x', 'y', 'type', 'region']:
            small[key] = t[key][keep]
        out.append(small)
    return out


# two tissues with the same composition and different layouts
def make_pair(n_each, seed, pair, n_types, thetas, niche_theta):
    first = pair % 3       # pairs start on different grid sizes, so density changes between pairs
    for attempt in range(first, len(GRID_FACTORS)):
        side = max(MIN_GRID_SIDE, math.ceil(math.sqrt(GRID_FACTORS[attempt] * n_each)))
        a = simulate_tissue(side, 100000 * seed + 1000 * pair + 10 * attempt, n_types, thetas, niche_theta)
        b = simulate_tissue(side, 100000 * seed + 1000 * pair + 10 * attempt + 1, n_types, thetas, niche_theta)
        rng = np.random.default_rng(100000 * seed + 1000 * pair + 10 * attempt + 2)
        both = match_composition([a, b], n_each, rng, n_types)
        say(f'pair {pair}: grid side {side}, attempt {attempt}, '
            f'{"matched" if both is not None else "no match, trying a bigger grid"}')
        if both is not None:
            return both, side, attempt != first
    raise SystemExit('ERROR: could not match compositions for pair ' + str(pair) + ' - add a bigger GRID_FACTOR')


# all the cells of one dataset, pair by pair
def make_cells(size, seed, n_types, thetas, niche_theta):
    n_each = size // 10
    parts = {'x': [], 'y': [], 'type': [], 'region': [], 'sample': []}
    sides = []
    bigger = []
    for pair in range(N_SAMPLES // 2):
        both, side, retried = make_pair(n_each, seed, pair, n_types, thetas, niche_theta)
        if retried:
            bigger.append(pair)
        for j in range(2):
            for key in ['x', 'y', 'type', 'region']:
                parts[key].append(both[j][key])
            parts['sample'].append(np.full(len(both[j]['x']), 2 * pair + j, dtype=np.int64))
            sides.append(side)
    cells = {key: np.concatenate(v) for key, v in parts.items()}
    return cells, sides, bigger


# the cell types of the 25 nearest cells of every cell, in the same sample
def neighbor_counts(x, y, types, samples, n_types):
    from scipy.spatial import cKDTree
    counts = np.zeros((len(x), n_types), dtype=np.int64)
    keep = np.zeros(len(x), dtype=bool)
    for s in np.unique(samples):
        rows = np.flatnonzero(samples == s)
        if len(rows) < N_NEIGHBORS + 1:
            print('dropping sample', s, 'with only', len(rows), 'cells')
            continue
        points = np.column_stack([x[rows], y[rows]])
        dist, nbr = cKDTree(points).query(points, k=N_NEIGHBORS + 1)
        for i in range(len(rows)):
            others = []
            for j in nbr[i]:
                if j != i:                          # skip the cell itself
                    others.append(j)
            for j in others[:N_NEIGHBORS]:
                counts[rows[i], types[rows[j]]] += 1
        keep[rows] = True
    return counts, keep


# the team's tissue code (section 9), unchanged
def save_dataset(folder, counts, ids, cells, types):
    os.makedirs(folder, exist_ok=True)
    np.save(folder + '/profiles.npy', (counts / N_NEIGHBORS).astype(np.float64))
    np.save(folder + '/ids.npy', ids.astype(np.int64))
    np.save(folder + '/samples.npy', cells['sample'].astype(np.int64))
    np.save(folder + '/regions.npy', cells['region'].astype(np.int64))
    np.save(folder + '/coords.npy', np.column_stack([cells['x'], cells['y']]))
    np.save(folder + '/cell_types.npy', types.astype(np.int64))


# Shaker's sign_dataset (Shaker's original notebook), with the hash tables sized by T
def sign_dataset(folder, n_types):
    from .minhash_any import binary_minhash, hash_for, weighted_minhash
    profiles = np.load(folder + '/profiles.npy')
    hash_params = hash_for(n_types)
    for k in K_LIST:
        np.save(folder + '/signatures_K' + str(k) + '.npy', weighted_minhash(profiles, hash_params, k))
        np.save(folder + '/binary_signatures_K' + str(k) + '.npy', binary_minhash(profiles, hash_params, k))
    np.savez(folder + '/sketch_parameters.npz', r=hash_params['r'], c=hash_params['c'],
             beta=hash_params['beta'], binary_u=hash_params['binary_u'], seed=SEED)


# 4. The split with the lean loader

# what make_split gets instead of load_dataset: ids, samples and regions,
# with the profiles checked a block at a time and never held in full
def lean_split_loader(data_dir):
    return lean_load(data_dir, with_counts=False)


# make_split itself is unchanged. It looks up load_dataset in shared_any.py when it
# runs, so for this one call shared_any.load_dataset is the lean loader, and the
# team's load_dataset is put back afterwards (also if make_split fails).
def make_split_lean(folder, seed):
    team_loader = shared_any.load_dataset
    shared_any.load_dataset = lean_split_loader
    try:
        return make_split(folder, int(seed), N_QUERIES, n_val_samples=N_QUERY_SAMPLES,
                          n_test_samples=N_QUERY_SAMPLES)
    finally:
        shared_any.load_dataset = team_loader


# 5. One dataset (child process)

# this process: memory in use now, and the most it has used so far (Windows peak working set)
def memory_mb():
    import psutil
    info = psutil.Process().memory_info()
    return [round(info.rss / 1e6, 1), round(getattr(info, 'peak_wset', info.rss) / 1e6, 1)]


# make one dataset (runs in its own process)
def child(n_types, seed, alpha, folder, sign, size=SIZE):
    import tracemalloc
    memory = {}
    traced = {}
    thetas, niche_theta, w = build_config(n_types, seed, alpha)
    # small self-check: SimSpace accepts these tables on a tiny grid
    t = simulate_tissue(12, 1, n_types, thetas, niche_theta)
    assert t['type'].min() >= 0 and t['type'].max() < n_types and t['region'].max() < N_NICHES
    memory['after_self_check'] = memory_mb()
    say(f'self-check passed: SimSpace runs with {n_types} types (memory now / peak so far: '
        f'{memory["after_self_check"][0]:.0f} / {memory["after_self_check"][1]:.0f} MB)')
    start = time.perf_counter()
    cells, sides, bigger = make_cells(size, seed, n_types, thetas, niche_theta)
    simspace_s = time.perf_counter() - start
    memory['after_tissues'] = memory_mb()
    say(f'tissues done: {len(cells["x"])} cells in {len(np.unique(cells["sample"]))} samples '
        f'(memory now / peak so far: {memory["after_tissues"][0]:.0f} / {memory["after_tissues"][1]:.0f} MB)')

    # From here on, tracemalloc measures the most numpy memory each step needs
    # (numpy reports its arrays to tracemalloc). It starts after the tissues are
    # made, so SimSpace runs at full speed.
    tracemalloc.start()
    start = time.perf_counter()
    ids = np.random.default_rng(5000 + seed).permutation(len(cells['x']))
    counts, keep = neighbor_counts(cells['x'], cells['y'], cells['type'], cells['sample'], n_types)
    if not keep.all():
        raise SystemExit('ERROR: some samples were dropped, the rows would not line up')
    save_dataset(folder, counts, ids, cells, cells['type'])
    profiles_s = time.perf_counter() - start
    traced['profiles'] = tracemalloc.get_traced_memory()[1]
    memory['after_profiles'] = memory_mb()
    tracemalloc.reset_peak()
    make_split_lean(folder, seed)
    traced['split'] = tracemalloc.get_traced_memory()[1]
    memory['after_split'] = memory_mb()
    say(f'profiles and split.json saved (numpy peak: profiles step {traced["profiles"] / 1e6:.0f} MB, '
        f'split step {traced["split"] / 1e6:.0f} MB; memory now / peak so far: '
        f'{memory["after_split"][0]:.0f} / {memory["after_split"][1]:.0f} MB)')

    signing_s = 0.0
    if sign:
        tracemalloc.reset_peak()
        start = time.perf_counter()
        sign_dataset(folder, n_types)
        signing_s = time.perf_counter() - start
        traced['signing'] = tracemalloc.get_traced_memory()[1]
        memory['after_signing'] = memory_mb()
        say(f'signatures saved (numpy peak: signing step {traced["signing"] / 1e6:.0f} MB; memory now / '
            f'peak so far: {memory["after_signing"][0]:.0f} / {memory["after_signing"][1]:.0f} MB)')
    tracemalloc.stop()

    facts = {'n_cells': int(len(cells['x'])), 'simspace_s': simspace_s, 'profiles_s': profiles_s,
             'signing_s': signing_s, 'grid_sides': sides, 'pairs_on_bigger_grid': bigger,
             'memory_mb_now_and_peak': memory, 'numpy_peak_bytes_by_step': traced}
    print('FACTS ' + json.dumps(facts), flush=True)


# 6. The watcher (parent process)

# time_limit None means no time limit: the dataset runs to the end
def run_child(n_types, seed, alpha, folder, sign, size=SIZE, time_limit=TIME_LIMIT_S):
    import psutil
    args = [sys.executable, '-u', '-m', 'sketchsearch.gen_types', '--child', str(n_types), str(seed),
            repr(float(alpha)), folder, '1' if sign else '0', str(size)]
    # one BLAS thread: with 8 threads the BLAS library asks Windows for more memory
    # than this laptop can promise and the child stops at start-up
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['PYTHONPATH'] = REPO + os.pathsep + env.get('PYTHONPATH', '')    # so the child finds the package
    start = time.perf_counter()
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=env)
    watched = psutil.Process(proc.pid)
    # on Windows the python.exe of a virtual environment is a small launcher that
    # starts the real Python as its own child, so watch the launcher and every child
    peak_each = {}
    peak_sum = 0
    stopped = ''
    facts = None
    import threading
    lines = []

    def read_output():
        for line in proc.stdout:
            lines.append(line)
            print('    ' + line.rstrip(), flush=True)
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    while proc.poll() is None:
        try:
            family = [watched] + watched.children(recursive=True)
        except (psutil.Error, OSError):        # OSError: Windows ran short of memory for the listing
            family = [watched]
        now = 0
        for p in family:
            try:
                info = p.memory_info()
                now += info.rss
                peak_each[p.pid] = max(peak_each.get(p.pid, 0), info.rss, getattr(info, 'peak_wset', 0))
            except (psutil.Error, OSError):
                pass
        peak_sum = max(peak_sum, now)
        elapsed = time.perf_counter() - start
        if time_limit is not None and elapsed > time_limit:
            stopped = f'stopped: time limit {time_limit} s'
        elif max([peak_sum] + list(peak_each.values())) > MEMORY_LIMIT_BYTES:
            stopped = (f'stopped: memory limit {MEMORY_LIMIT_BYTES / 1e9:.1f} GB '
                       f'(at {elapsed / 60:.1f} min; last step: {last_step(lines)})')
        if stopped:
            for p in reversed(family):
                try:
                    p.kill()
                except psutil.Error:
                    pass
            proc.wait()
            break
        time.sleep(POLL_S)
    reader.join(timeout=10)
    wall = time.perf_counter() - start
    for line in lines:
        if line.startswith('FACTS '):
            facts = json.loads(line[6:])
    status = stopped or ('ok' if proc.returncode == 0 and facts is not None else
                         'failed: exit code ' + str(proc.returncode))
    return {'wall_s': wall, 'peak_tree_bytes': peak_sum,
            'peak_one_process_bytes': max(peak_each.values()) if peak_each else 0,
            'n_processes': len(peak_each), 'status': status, 'facts': facts,
            'peak_by_process_bytes': sorted(peak_each.values())}


# the last progress line the child printed, to record where a stopped run was
def last_step(lines):
    for line in reversed(list(lines)):
        if line.startswith('['):
            return line.strip()[:120].replace(',', ';')
    return 'none'


# one row of the generation log
def log_row(name, n_types, seed, alpha, folder, run):
    os.makedirs(LOG_FOLDER, exist_ok=True)
    new = not os.path.exists(LOG_PATH)
    facts = run['facts'] or {}
    row = {'dataset': name, 'n_types': n_types, 'seed': seed, 'dirichlet_alpha': alpha,
           'n_cells': facts.get('n_cells', ''), 'wall_s': round(run['wall_s'], 1),
           'simspace_s': round(facts['simspace_s'], 1) if 'simspace_s' in facts else '',
           'profiles_s': round(facts['profiles_s'], 1) if 'profiles_s' in facts else '',
           'signing_s': round(facts['signing_s'], 1) if 'signing_s' in facts else '',
           'peak_tree_bytes': run['peak_tree_bytes'], 'peak_one_process_bytes': run['peak_one_process_bytes'],
           'n_processes': run['n_processes'],
           'grid_sides': ';'.join(str(x) for x in facts.get('grid_sides', [])),
           'pairs_on_bigger_grid': ';'.join(str(x) for x in facts.get('pairs_on_bigger_grid', [])),
           'status': run['status'], 'folder': folder.replace(PROJECT + '/', ''),
           'finished_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
    f = open(LOG_PATH, 'a', newline='')
    writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
    if new:
        writer.writeheader()
    writer.writerow(row)
    f.close()


# 7. Checks

# 1. at T = 10 the tables are the team's, bit for bit
def self_check():
    team, team_niche = build_team_config()
    thetas, niche, w = build_config(10, 0, 1.0)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(team, thetas)), 'T = 10 tables differ from the team'
    assert niche.tobytes() == team_niche.tobytes()
    assert np.all(w == 1.0)
    # 2. at T = 50 and 200: every subtype copies its parent's row and column, plus one
    #    constant per row; the weights of each (region, parent) add to 1
    for n_types in [50, 200]:
        S = n_types // N_PARENTS
        state = np.random.get_state()[1].copy()
        thetas, _, w = build_config(n_types, 1, 1.0)
        assert np.array_equal(np.random.get_state()[1], state), 'the weights touched the global random stream'
        assert np.allclose(w.sum(axis=2), 1.0) and w.shape == (N_NICHES, N_PARENTS, S)
        for g in range(N_NICHES):
            for a in [0, S - 1, n_types // 2, n_types - 1]:
                p, s = a // S, a % S
                row = thetas[g][a] - (THETA_FAVORED / PHI) * np.log(S * w[g, p, s])
                assert np.allclose(row, team[g][p][np.arange(n_types) // S], atol=1e-12)
    # 3. the same seed and T give the same weights; another seed gives other weights
    assert np.array_equal(subtype_weights(50, 0, 1.0), subtype_weights(50, 0, 1.0))
    assert not np.array_equal(subtype_weights(50, 0, 1.0), subtype_weights(50, 1, 1.0))
    # 4. the header-only shape check accepts a finished 10K dataset and rejects a wrong size or T
    known = OUT_FOLDER + '/T50_n10000_s0'
    if os.path.exists(known + '/profiles.npy'):
        assert check_shape(known, 50, SIZE) == [], check_shape(known, 50, SIZE)
        assert check_shape(known, 50, BIG_SIZE) and check_shape(known, 200, SIZE)
    assert BIG_SIZE * N_SAMPLES // 10 == 140000 and SINGLE_SEED_S == 4500
    # 5. the lean loader gives what load_dataset gives; make_split with it writes the same
    #    split.json as with the team's loader; the team's loader is put back afterwards
    self_check_lean()
    check_lean_split()
    if os.path.exists(known + '/profiles.npy'):
        assert same_as_team(lean_split_loader(known), shared_any.load_dataset(known), with_counts=False) is None
    # (SimSpace itself is tried on a tiny grid at the start of each child, so this
    # parent process does not load SimSpace and its large imports; memory is tight)
    print('Self-check passed: the T = 10 tables are the team\'s bit for bit; at T = 50 and 200 each subtype '
          'is its parent plus one constant per row, and the weights add to 1 and use their own random '
          'stream; make_split with the lean loader writes the same split as with load_dataset.', flush=True)


# A tiny dataset with 14 samples of 20 rows, saved twice: make_split with the
# team's loader and with the lean loader must write the same split.json, apart
# from the time it was made. (Each pair of query samples has 40 rows, fewer than
# 200, so all 40 are taken; the random choice still runs and orders them.)
def check_lean_split():
    import tempfile
    team_loader = shared_any.load_dataset
    rng = np.random.default_rng(1)
    counts = rng.multinomial(N_NEIGHBORS, np.full(4, 0.25), size=14 * 20)
    made = []
    with tempfile.TemporaryDirectory() as root:
        for way in ['team', 'lean']:
            folder = root + '/' + way
            os.makedirs(folder)
            np.save(folder + '/profiles.npy', (counts / N_NEIGHBORS).astype(np.float64))
            np.save(folder + '/ids.npy', np.random.default_rng(2).permutation(14 * 20).astype(np.int64))
            np.save(folder + '/samples.npy', np.repeat(np.arange(14), 20).astype(np.int64))
            if way == 'team':
                make_split(folder, 3, N_QUERIES, n_val_samples=N_QUERY_SAMPLES, n_test_samples=N_QUERY_SAMPLES)
            else:
                make_split_lean(folder, 3)
            made.append(json.load(open(folder + '/split.json')))
    assert shared_any.load_dataset is team_loader, 'the team loader was not put back'
    for split in made:
        split.pop('created_utc')
    assert made[0] == made[1] and len(made[0]['val_query_ids']) == 40, 'the lean split differs'


# None if the two files are byte for byte the same, else a short description
def first_difference(a_path, b_path):
    a = open(a_path, 'rb').read()
    b = open(b_path, 'rb').read()
    if a == b:
        return None
    if a_path.endswith('.npy'):
        x = np.load(a_path)
        y = np.load(b_path)
        if x.shape != y.shape or x.dtype != y.dtype:
            return f'shape/type {x.shape} {x.dtype} vs {y.shape} {y.dtype}'
        bad = np.argwhere(x != y)
        if len(bad):
            pos = tuple(int(v) for v in bad[0])
            return f'first different element at {pos}: {x[pos]!r} vs {y[pos]!r} ({len(bad)} differ)'
    n = min(len(a), len(b))
    at = next((i for i in range(n) if a[i] != b[i]), n)
    return f'first different byte at {at} (sizes {len(a)} and {len(b)})'


# make the 10-type dataset again and compare it byte for byte
def prove_t10(folder=PROOF_FOLDER):
    if os.path.exists(folder):
        raise SystemExit('Refusing: ' + folder + ' already exists. Delete it to run the proof again.')
    print('Regenerating clean n10000 seed 0 at T = 10 in', folder, flush=True)
    run = run_child(10, 0, 1.0, folder, sign=False, size=SIZE)
    log_row('T10_n10000_s0 (regenerated for the proof)', 10, 0, 1.0, folder, run)
    if run['status'] != 'ok':
        raise SystemExit('STOP: the regeneration did not finish: ' + run['status'])
    print()
    for name in ['cell_types.npy', 'coords.npy', 'regions.npy', 'profiles.npy', 'ids.npy', 'samples.npy']:
        diff = first_difference(folder + '/' + name, TEAM_T10 + '/' + name)
        if diff:
            raise SystemExit('STOP: ' + name + ' differs from the team dataset: ' + diff)
        print('  identical byte for byte:', name)
    # split.json holds the time it was made, so that one field always differs;
    # with the saved time put back, the whole file must be the same byte for byte
    mine = json.load(open(folder + '/split.json'))
    theirs = json.load(open(TEAM_T10 + '/split.json'))
    fields = [k for k in set(mine) | set(theirs) if k != 'created_utc' and mine.get(k) != theirs.get(k)]
    if fields:
        raise SystemExit('STOP: split.json differs from the team dataset in ' + ', '.join(sorted(fields)))
    text = open(folder + '/split.json', 'rb').read().replace(
        mine['created_utc'].encode(), theirs['created_utc'].encode())
    if text != open(TEAM_T10 + '/split.json', 'rb').read():
        raise SystemExit('STOP: split.json differs in layout from the team dataset')
    print('  identical byte for byte once the creation time is put back: split.json '
          f'(made {mine["created_utc"]}, team file {theirs["created_utc"]})')
    print()
    print(f'Summary: regenerating clean n10000 seed 0 at T = 10 with the subtype split gives the team dataset '
          f'exactly (cell types, positions, regions, profiles, IDs, samples and split.json). It took '
          f'{run["wall_s"]:.0f} s with a peak of {run["peak_tree_bytes"] / 1e6:.0f} MB. The existing T = 10 '
          f'datasets can be reused.')


# Reads only the file headers (memory-mapped), so this parent process never holds
# the profile table. (At 140000 x 200 it is 224 MB as float64, and load_dataset
# makes several copies of it, about 1.3 GB in all, in a process nobody watches.)
def check_shape(folder, n_types, size):
    n_rows = size * N_SAMPLES // 10
    problems = []
    for name in ['profiles.npy', 'ids.npy', 'split.json']:
        if not os.path.exists(folder + '/' + name):
            problems.append('missing ' + name)
    if problems:
        return problems
    profiles = np.load(folder + '/profiles.npy', mmap_mode='r')
    if profiles.shape != (n_rows, n_types):
        problems.append('profiles shape ' + str(profiles.shape))
    ids = np.load(folder + '/ids.npy', mmap_mode='r')
    if ids.shape != (n_rows,):
        problems.append('ids shape ' + str(ids.shape))
    for k in K_LIST:
        for kind in ['signatures', 'binary_signatures']:
            path = folder + '/' + kind + '_K' + str(k) + '.npy'
            if not os.path.exists(path):
                problems.append('missing ' + kind + '_K' + str(k))
                continue
            sig = np.load(path, mmap_mode='r')
            if sig.shape[0] != n_rows:
                problems.append(kind + '_K' + str(k) + ' shape ' + str(sig.shape))
            if kind == 'binary_signatures' and sig.dtype != np.uint8:
                problems.append(kind + '_K' + str(k) + ' dtype ' + str(sig.dtype))
    return problems


# one row per requested 100K dataset: made, killed, failed or not made
def b2_row(name, n_types, seed, size, outcome, run=None, note=''):
    os.makedirs(LOG_FOLDER, exist_ok=True)
    new = not os.path.exists(B2_STATUS_PATH)
    row = {'dataset': name, 'n_types': n_types, 'seed': seed, 'size': size, 'outcome': outcome,
           'wall_min': round(run['wall_s'] / 60, 1) if run else '',
           'peak_tree_mb': round(run['peak_tree_bytes'] / 1e6) if run else '', 'note': note,
           'finished_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
    f = open(B2_STATUS_PATH, 'a', newline='')
    writer = csv.DictWriter(f, fieldnames=B2_STATUS_COLUMNS)
    if new:
        writer.writeheader()
    writer.writerow(row)
    f.close()


# a stopped run leaves part of a dataset; move it out of data/ so it is never used
def put_aside(folder, name):
    import shutil
    if not os.path.exists(folder):
        return ''
    target = SCRATCH + '/' + name + '_stopped'
    n = 2
    while os.path.exists(target):
        target = SCRATCH + '/' + name + '_stopped' + str(n)
        n += 1
    os.makedirs(SCRATCH, exist_ok=True)
    shutil.move(folder, target)
    return target


# make every requested dataset, one process each
def generate(types, seeds, alpha, replace, size=SIZE):
    big = size == BIG_SIZE
    jobs = []
    for n_types in types:
        for seed in seeds:
            name = f'T{n_types}_n{size}_s{seed}'
            folder = OUT_FOLDER + '/' + name
            if os.path.exists(folder + '/profiles.npy') and not replace:
                print('already have', name, '(use --replace to make it again)')
                continue
            jobs.append((n_types, seed, name, folder))
    total_start = time.perf_counter()
    done = []
    not_made = []
    single_seed = {}             # T -> the 100K dataset that took more than 75 minutes
    for n_types, seed, name, folder in jobs:
        if big and n_types in single_seed:
            note = f'{single_seed[n_types]} took more than {SINGLE_SEED_S // 60} minutes'
            print(f'Not making {name}: T = {n_types} is single-seed at 100K ({note})', flush=True)
            b2_row(name, n_types, seed, size, 'not made: T is single-seed', note=note)
            not_made.append((name, 'not made: T is single-seed'))
            continue
        if os.path.exists(folder):
            # --replace: clear the old files first (make_split never overwrites)
            for f in os.listdir(folder):
                os.remove(folder + '/' + f)
        print(f'Making {name} (alpha {alpha})', flush=True)
        run = run_child(n_types, seed, alpha, folder, sign=True, size=size,
                        time_limit=None if big else TIME_LIMIT_S)
        log_row(name, n_types, seed, alpha, folder, run)
        print(f'  {name}: {run["status"]} in {run["wall_s"] / 60:.1f} min, '
              f'peak {run["peak_tree_bytes"] / 1e6:.0f} MB', flush=True)
        problems = check_shape(folder, n_types, size) if run['status'] == 'ok' else []
        if run['status'] != 'ok' or problems:
            outcome = run['status'] if run['status'] != 'ok' else 'failed: ' + '; '.join(problems)
            if not big:
                raise SystemExit('STOP: ' + name + ' did not finish: ' + outcome)
            moved = put_aside(folder, name)
            b2_row(name, n_types, seed, size, outcome.split(' (')[0], run,
                   note=outcome + ('; partial files moved to ' + moved if moved else ''))
            not_made.append((name, outcome))
            print(f'  recorded; partial files moved to {moved or "(none)"}; going on with the next one',
                  flush=True)
            continue
        if big:
            outcome = 'made'
            note = ''
            if run['wall_s'] > SINGLE_SEED_S:
                single_seed[n_types] = name
                outcome = 'made (T is single-seed)'
                note = f'took {run["wall_s"] / 60:.1f} min, more than {SINGLE_SEED_S // 60}'
            b2_row(name, n_types, seed, size, outcome, run, note=note)
        done.append((name, run))
    print()
    print(f'Summary: made {len(done)} of {len(jobs)} requested datasets at size {size} in '
          f'{(time.perf_counter() - total_start) / 60:.1f} minutes (Dirichlet alpha {alpha}). Each one made has '
          f'{size * N_SAMPLES // 10} profiles, split.json and signatures for K = 32, 64, 128. '
          f'Times and peak memory are in {LOG_PATH.replace(PROJECT + "/", "")}'
          + (f'; outcomes in {B2_STATUS_PATH.replace(PROJECT + "/", "")}.' if big else '.'))
    for name, run in done:
        print(f'  {name}: {run["wall_s"] / 60:.1f} min, peak {run["peak_tree_bytes"] / 1e6:.0f} MB')
    for name, outcome in not_made:
        print(f'  {name}: {outcome}')
    for n_types, name in single_seed.items():
        print(f'  T = {n_types} is single-seed at 100K: {name} took more than {SINGLE_SEED_S // 60} minutes')


RESAVE_LOG = LOG_FOLDER + '/binary_resave.txt'


# Binary signatures were int16 when the first many-type datasets were made; they
# are now uint8. Sign each existing dataset again, check the type numbers are the
# same as in the old file, and save the uint8 version. The weighted files are not touched.
def resave_binary():
    from .save_output import save_output
    from .minhash_any import binary_minhash, hash_for
    save_output(RESAVE_LOG)
    names = sorted(n for n in os.listdir(OUT_FOLDER) if os.path.exists(OUT_FOLDER + '/' + n + '/profiles.npy'))
    n_files = 0
    for name in names:
        folder = OUT_FOLDER + '/' + name
        profiles = np.load(folder + '/profiles.npy')
        for k in K_LIST:
            path = folder + '/binary_signatures_K' + str(k) + '.npy'
            old = np.load(path)
            fresh = binary_minhash(profiles, hash_for(profiles.shape[1]), k)
            if fresh.dtype != np.uint8 or fresh.shape != old.shape or not np.array_equal(fresh, old):
                raise SystemExit('STOP: ' + name + ' K=' + str(k) + ': fresh binary signatures differ from the '
                                 'saved ' + str(old.dtype) + ' file')
            if old.dtype != np.uint8:
                np.save(path, fresh)
                n_files += 1
                print(f'  {name} K={k}: same type numbers (0 to {int(fresh.max())}); saved as uint8 '
                      f'(was {old.dtype}, {old.nbytes} -> {fresh.nbytes} bytes)')
            else:
                print(f'  {name} K={k}: already uint8 and identical, left as it is')
    print()
    print(f'Summary: {n_files} binary signature files in {len(names)} datasets were saved again as uint8. '
          f'Every one has exactly the same type numbers as before; only the storage type changed '
          f'(1 byte per position instead of 2).')


START = time.perf_counter()


# read the options and run the chosen part
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 0 and argv[0] == '--child':
        n_types, seed, alpha, folder, sign, size = argv[1:7]
        child(int(n_types), int(seed), float(alpha), folder, sign == '1', int(size))
        return
    parser = argparse.ArgumentParser(description='Make synthetic datasets with T cell types.')
    parser.add_argument('--prove-t10', action='store_true')
    parser.add_argument('--types', type=int, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--replace', action='store_true')
    parser.add_argument('--resave-binary', action='store_true')
    parser.add_argument('--proof-folder', default=PROOF_FOLDER)
    parser.add_argument('--size', type=int, default=SIZE, choices=[SIZE, BIG_SIZE])
    args = parser.parse_args(argv)
    if args.prove_t10:
        from .save_output import save_output
        save_output(PROOF_OUTPUT)                  # the proof is saved, not only printed
    elif args.types and args.size == BIG_SIZE:
        from .save_output import save_output
        save_output(LOG_FOLDER + '/generation_100k.txt')
    self_check()
    if args.resave_binary:
        resave_binary()
    elif args.prove_t10:
        prove_t10(args.proof_folder)
    elif args.types:
        generate(args.types, args.seeds, args.alpha, args.replace, args.size)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
