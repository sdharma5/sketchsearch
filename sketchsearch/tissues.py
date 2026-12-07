"""Tissue step: makes the synthetic tissues with SimSpace and turns every cell
into a neighborhood profile. run() goes through all of it in order. Needs simspace."""

from . import config

FOLDER = config.FOLDER


# 2. Settings
# - Each dataset has 14 tissue samples with `size / 10` cells each. After Yash's split, 10 samples are the index (so the index has exactly `size` neighborhoods), 2 are validation and 2 are test.
# - Samples come in pairs. The two samples in a pair have exactly the same cell-type counts but a different layout. Pairs start on different grid sizes, so cell density changes between pairs.
# - Noisy versions are only made for the sizes in `NOISE_SIZES`, to keep Drive space small (Shaker's signatures for one 10^5 folder are about 250 MB).
# - Folder names: `n10000_seed0` for clean, `n10000_seed0_noise5` etc. for noise.
import numpy as np
import math
import os
import time
from scipy.spatial import cKDTree
import simspace as ss
from simspace import spatial as ss_spatial

N_TYPES = 10                    # type0 ... type9, always in that order
N_NEIGHBORS = 25                # each profile = the 25 nearest other cells
SIZES = [1000, 10000, 100000]   # neighborhoods in the index
SEEDS = [0, 1, 2]
NOISE_PCTS = [5, 10, 20]        # 0% is the clean dataset itself
NOISE_SIZES = [1000, 10000]     # sizes that also get noisy versions
N_SAMPLES = 14                  # 7 pairs
N_NICHES = 5                    # planted regions

DATA_FOLDER = FOLDER + '/data'
FIG_FOLDER = FOLDER + '/figures'
EXAMPLE = 'n10000_seed0'        # used for the checks and plots

# simspace settings, the same for every sample so region 2 means the same kind of region everywhere
CONFIG_SEED = 12345
THETA_FAVORED = 0.8             # how much a region's favored types like each other
THETA_NOISE = 0.3               # random likes/dislikes for every other pair of types
THETA_DIAG = 0.6                # how much a type likes itself
FAVORED_PER_NICHE = 3           # region g favors types 2g, 2g+1, 2g+2 (mod 10)
NICHE_THETA_OFFDIAG = -0.2      # regions push each other away a little
PHI = 5.0
CELL_SWEEPS = 4
NICHE_SWEEPS = 6
CELL_NEIGHBOR_DISTANCE = 3
NICHE_NEIGHBOR_DISTANCE = 5     # bigger = bigger, smoother regions
JITTER = 0.2                    # moves cells off the grid a little so distances don't tie

GRID_FACTORS = [1.5, 2.0, 3.0, 5.0]   # grid spots per cell we want. bigger grid = cells more spread out
MIN_GRID_SIDE = 40

os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(FIG_FOLDER, exist_ok=True)


# 3. SimSpace settings
# SimSpace first paints the grid with regions (niches), then fills each region with cell types. `thetas` has one 10 x 10 table per region: how much each pair of types likes to sit next to each other. Each region strongly favors 3 types, so regions look different from each other.
# simspace settings: one table per region of how much each pair of types likes to be together
def build_config():
    rng = np.random.default_rng(CONFIG_SEED)
    thetas = []
    for g in range(N_NICHES):
        T = rng.uniform(-THETA_NOISE, THETA_NOISE, (N_TYPES, N_TYPES))
        T = (T + T.T) / 2                          # has to be symmetric
        np.fill_diagonal(T, THETA_DIAG)
        favored = []
        for i in range(FAVORED_PER_NICHE):
            favored.append((2 * g + i) % N_TYPES)
        for a in favored:
            for b in favored:
                T[a, b] = THETA_FAVORED
        thetas.append(T)
    niche_theta = np.full((N_NICHES, N_NICHES), NICHE_THETA_OFFDIAG)
    np.fill_diagonal(niche_theta, 1.0)
    return thetas, niche_theta

# build them once so every sample uses the same regions
THETAS, NICHE_THETA = build_config()


# 4. One tissue sample
# One SimSpace tissue on a side x side grid. Returns x, y, cell type and region for every cell. Gene expression from SimSpace is not used.
# simulate one tissue and keep x, y, cell type and region for every cell
def simulate_tissue(side, seed):
    sim = ss.SimSpace(shape=(side, side), num_states=N_TYPES, theta=THETAS,
                      num_iterations=CELL_SWEEPS, phi=PHI,
                      neighborhood=ss_spatial.generate_offsets(CELL_NEIGHBOR_DISTANCE, 'manhattan'),
                      random_seed=int(seed))
    # set up the grid, paint the regions, then fill in the cell types
    sim.initialize()
    sim.create_niche(num_niches=N_NICHES, n_iter=NICHE_SWEEPS, theta_niche=NICHE_THETA,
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


# 5. Pairs of tissues with the same composition
# Simulate two tissues with different seeds, so the layouts are completely different. Then delete random cells of the over-represented types until both have exactly the same count of every type, and exactly `n_each` cells. Cells are only deleted, never relabeled.
#
# The grid is made bigger than needed first. If there aren't enough cells of some type to match, try a bigger grid.
# delete random cells until every tissue has the same count of each type
def match_composition(tissues, n_each, rng):
    counts = []
    for t in tissues:
        counts.append(np.bincount(t['type'], minlength=N_TYPES))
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
        for typ in range(N_TYPES):
            rows = np.flatnonzero(t['type'] == typ)
            keep.extend(rng.choice(rows, size=target[typ], replace=False).tolist())
        keep = np.sort(np.array(keep, dtype=np.int64))
        small = {}
        for key in ['x', 'y', 'type', 'region']:
            small[key] = t[key][keep]
        out.append(small)
    return out

# two tissues with the same composition, try a bigger grid if it doesn't work
def make_pair(n_each, seed, pair):
    first = pair % 3       # pairs start on different grid sizes, so density changes between pairs
    for attempt in range(first, len(GRID_FACTORS)):
        side = max(MIN_GRID_SIDE, math.ceil(math.sqrt(GRID_FACTORS[attempt] * n_each)))
        a = simulate_tissue(side, 100000 * seed + 1000 * pair + 10 * attempt)
        b = simulate_tissue(side, 100000 * seed + 1000 * pair + 10 * attempt + 1)
        rng = np.random.default_rng(100000 * seed + 1000 * pair + 10 * attempt + 2)
        both = match_composition([a, b], n_each, rng)
        if both is not None:
            return both, side
    print('ERROR: could not match compositions for pair', pair, '- add a bigger GRID_FACTOR')
    return None, None

# all 14 samples (7 pairs) of one dataset put together
def make_cells(size, seed):
    n_each = size // 10
    x = []
    y = []
    types = []
    regions = []
    samples = []
    sides = []
    for pair in range(N_SAMPLES // 2):
        both, side = make_pair(n_each, seed, pair)
        for j in range(2):
            t = both[j]
            x.append(t['x'])
            y.append(t['y'])
            types.append(t['type'])
            regions.append(t['region'])
            samples.append(np.full(len(t['x']), 2 * pair + j, dtype=np.int64))
            sides.append(side)
    cells = {}
    cells['x'] = np.concatenate(x)
    cells['y'] = np.concatenate(y)
    cells['type'] = np.concatenate(types)
    cells['region'] = np.concatenate(regions)
    cells['sample'] = np.concatenate(samples)
    cells['grid_side'] = sides
    return cells


# 6. Label noise
# Pretend some cells were typed wrong: exactly `round(p * n)` cells get a different type, picked at random from the other 9. This happens before the profiles are made.
#
# The noise is nested: the cells changed at 5% are also changed (to the same wrong type) at 10% and 20%, so the noise levels compare fairly. Regions are never changed.
# give pct% of the cells a wrong type, same cells at every noise level
def add_label_noise(types, pct, seed):
    rng = np.random.default_rng(7000 + seed)
    order = rng.permutation(len(types))            # same order for every noise level, so the sets are nested
    shift = rng.integers(1, N_TYPES, size=len(types))   # 1 to 9, so the new type is never the old one
    n_flip = int(round(pct / 100 * len(types)))
    noisy = types.copy()
    for i in order[:n_flip]:
        noisy[i] = (types[i] + shift[i]) % N_TYPES
    return noisy


# 7. Neighborhood profiles
# For each cell, find its 25 nearest other cells in the same sample (normal x, y distance) with a KD-tree. Count how many are each type, then divide by 25. Each profile has 10 columns and adds to 1.
#
# The tree is asked for 26 neighbors because the closest one is the cell itself. Samples with fewer than 26 cells are dropped (none should be, since every sample has at least 100).
# for each cell, count the types of its 25 nearest neighbors in the same sample
def neighbor_counts(x, y, types, samples):
    counts = np.zeros((len(x), N_TYPES), dtype=np.int64)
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


# 8. Check the profiles by hand
# 1. A tiny tissue where we know the answer: 30 cells on a line at x = 0, 1, ..., 29. Cells 0 to 14 are type1 and 15 to 29 are type2. The cell at x = 0 has neighbors x = 1 to 25, so 14 of type1 and 11 of type2.
# 2. 200 random cells from the example done the slow way: sort every distance in the sample and take the 25 closest other cells.
# 3. Every count row adds to 25.
# slow version of the same count, only used to check the fast one
def slow_counts(row, x, y, types, samples):
    same = np.flatnonzero(samples == samples[row])
    dist = np.sqrt((x[same] - x[row]) ** 2 + (y[same] - y[row]) ** 2)
    counts = np.zeros(N_TYPES, dtype=np.int64)
    found = 0
    for pos in np.argsort(dist, kind='stable'):
        if same[pos] == row:
            continue
        counts[types[same[pos]]] += 1
        found += 1
        if found == N_NEIGHBORS:
            break
    return counts


# 9. Save in the team format
# One folder per dataset in `data/`:
# - `profiles.npy`: one row per neighborhood, 10 columns (type0 to type9), fractions out of 25, rows add to 1
# - `ids.npy`: one unique whole-number ID per row. IDs are shuffled so an ID is not the row number. The same IDs are used in the noisy versions, so a query is the same cell at every noise level.
# - `samples.npy`: which tissue sample each row came from
# - `regions.npy`: the planted region of each row
# - `coords.npy` and `cell_types.npy`: x, y and the cell type used (after noise), only for plots
#
# Folders that already exist are skipped.
# folder name like n10000_seed0 or n10000_seed0_noise5
def folder_name(size, seed, pct):
    name = 'n' + str(size) + '_seed' + str(seed)
    if pct != 0:
        name = name + '_noise' + str(pct)
    return name

# save one dataset in the team format
def save_dataset(folder, counts, ids, cells, types):
    os.makedirs(folder, exist_ok=True)
    np.save(folder + '/profiles.npy', (counts / N_NEIGHBORS).astype(np.float64))
    np.save(folder + '/ids.npy', ids.astype(np.int64))
    np.save(folder + '/samples.npy', cells['sample'].astype(np.int64))
    np.save(folder + '/regions.npy', cells['region'].astype(np.int64))
    np.save(folder + '/coords.npy', np.column_stack([cells['x'], cells['y']]))
    np.save(folder + '/cell_types.npy', types.astype(np.int64))

# make a clean dataset and its noisy copies, skip the ones already saved
def make_dataset(size, seed):
    pcts = [0]
    if size in NOISE_SIZES:
        pcts = pcts + NOISE_PCTS
    todo = []
    for pct in pcts:
        if not os.path.exists(DATA_FOLDER + '/' + folder_name(size, seed, pct) + '/profiles.npy'):
            todo.append(pct)
    if len(todo) == 0:
        print('already have', folder_name(size, seed, 0), 'and its noise versions')
        return

    start = time.perf_counter()
    cells = make_cells(size, seed)
    ids = np.random.default_rng(5000 + seed).permutation(len(cells['x']))
    for pct in todo:
        types = add_label_noise(cells['type'], pct, seed)
        counts, keep = neighbor_counts(cells['x'], cells['y'], types, cells['sample'])
        if not keep.all():
            print('ERROR: some samples were dropped, the rows would not line up')
        save_dataset(DATA_FOLDER + '/' + folder_name(size, seed, pct), counts, ids, cells, types)
        print('saved', folder_name(size, seed, pct), len(counts), 'rows')
    print('   took', round(time.perf_counter() - start, 1), 's')


def run():
    # check that region 0 favors the types we expect
    print('region 0 favors types', [t for t in range(N_TYPES) if THETAS[0][t, t] == THETA_FAVORED])

    # one small tissue as a test run
    start = time.perf_counter()
    t = simulate_tissue(MIN_GRID_SIDE, 0)
    print(len(t['x']), 'cells in', round(time.perf_counter() - start, 1), 's')
    print('cells of each type:', np.bincount(t['type'], minlength=N_TYPES))

    # one full 10k example dataset, the two samples in a pair should have the same counts
    start = time.perf_counter()
    example_cells = make_cells(10000, 0)
    print('made', len(example_cells['x']), 'cells in', round(time.perf_counter() - start, 1), 's')
    print('grid side per sample:', example_cells['grid_side'])
    for s in [0, 1]:
        print('sample', s, 'type counts:', np.bincount(example_cells['type'][example_cells['sample'] == s], minlength=N_TYPES))

    # check that noise changes the right number of cells
    for pct in [0] + NOISE_PCTS:
        noisy = add_label_noise(example_cells['type'], pct, 0)
        print(pct, '% noise: changed', int((noisy != example_cells['type']).sum()), 'cells')

    # profiles for the example dataset
    start = time.perf_counter()
    example_counts, example_keep = neighbor_counts(example_cells['x'], example_cells['y'],
                                                   example_cells['type'], example_cells['sample'])
    print('counts for', len(example_counts), 'cells in', round(time.perf_counter() - start, 1), 's')
    print('cell 0 counts:', example_counts[0], ' profile:', example_counts[0] / N_NEIGHBORS)

    # check the profiles (toy line of cells, slow vs fast, rows add to 25)
    toy_x = np.arange(30) + np.linspace(0, 0.001, 30)     # tiny shift so no two distances tie
    toy_y = np.zeros(30)
    toy_type = np.array([1] * 15 + [2] * 15)
    toy_counts, toy_keep = neighbor_counts(toy_x, toy_y, toy_type, np.zeros(30, dtype=np.int64))
    print('check 1: cell at x=0 has', toy_counts[0], '(want 14 type1 and 11 type2)')
    if toy_counts[0][1] != 14 or toy_counts[0][2] != 11:
        print('ERROR: toy check failed')

    rng = np.random.default_rng(42)
    bad = 0
    for row in rng.choice(len(example_counts), size=200, replace=False):
        c = slow_counts(row, example_cells['x'], example_cells['y'], example_cells['type'], example_cells['sample'])
        if not np.array_equal(c, example_counts[row]):
            bad += 1
    print('check 2: slow and fast disagree on', bad, 'of 200 cells')

    print('check 3: rows that do not add to 25:', int((example_counts.sum(axis=1) != N_NEIGHBORS).sum()))

    # 10. Make every dataset
    # 3 sizes x 3 seeds, plus noise versions for the sizes in `NOISE_SIZES`. The 10^5 datasets are the slow part (SimSpace is pure Python).
    # make and save every dataset
    for size in SIZES:
        for seed in SEEDS:
            make_dataset(size, seed)

    # short readme in the data folder
    f = open(DATA_FOLDER + '/README.txt', 'w')
    f.write('made by sketchsearch/tissues.py\n')
    f.write('cell types: type0 ... type9 (columns of profiles.npy in that order)\n')
    f.write('neighbors per profile: ' + str(N_NEIGHBORS) + '\n')
    f.write('samples per dataset: ' + str(N_SAMPLES) + ', samples 2j and 2j+1 have the same cell-type counts\n')
    f.write('noise levels: 0 (no suffix) and ' + str(NOISE_PCTS) + ' for sizes ' + str(NOISE_SIZES) + '\n')
    f.close()

    # 11. Plots
    # 1. One pair from the example dataset, colored by cell type and by region. Same counts of every type, different layout.
    # 2. Effect of label noise: weighted Jaccard between each cell's noisy profile and its clean profile. 1.0 means unchanged.
    # 3. One cell, its 25 neighbors, and its profile.
    import matplotlib.pyplot as plt

    # plot one pair, colored by cell type and by region
    ex = DATA_FOLDER + '/' + EXAMPLE
    coords = np.load(ex + '/coords.npy')
    samples = np.load(ex + '/samples.npy')
    regions = np.load(ex + '/regions.npy')
    types = np.load(ex + '/cell_types.npy')
    profiles = np.load(ex + '/profiles.npy')

    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    for j in range(2):
        rows = samples == j
        ax[0, j].scatter(coords[rows, 0], coords[rows, 1], c=types[rows], cmap='tab10', vmin=-0.5, vmax=9.5, s=4)
        ax[0, j].set_title('sample ' + str(j) + ': cell type')
        ax[1, j].scatter(coords[rows, 0], coords[rows, 1], c=regions[rows], cmap='Set2', vmin=-0.5, vmax=N_NICHES - 0.5, s=4)
        ax[1, j].set_title('sample ' + str(j) + ': planted region')
        for a in [ax[0, j], ax[1, j]]:
            a.set_aspect('equal')
    plt.suptitle(EXAMPLE + ': same composition, different layout')
    plt.tight_layout()
    plt.savefig(FIG_FOLDER + '/tissues.png', dpi=130)
    plt.show()

    print('sample 0 type counts:', np.bincount(types[samples == 0], minlength=N_TYPES))
    print('sample 1 type counts:', np.bincount(types[samples == 1], minlength=N_TYPES))

    # how much the noise changes each profile
    values = []
    labels = []
    for pct in NOISE_PCTS:
        noisy_dir = DATA_FOLDER + '/' + EXAMPLE + '_noise' + str(pct)
        if not os.path.exists(noisy_dir + '/profiles.npy'):
            continue
        noisy = np.load(noisy_dir + '/profiles.npy')
        sim = np.minimum(profiles, noisy).sum(axis=1) / np.maximum(profiles, noisy).sum(axis=1)
        values.append(sim)
        labels.append(str(pct) + '%')
        print(pct, '% noise: median similarity to the clean profile', round(float(np.median(sim)), 3))

    if len(values) > 0:
        plt.figure(figsize=(6, 4))
        plt.boxplot(values, showfliers=False)
        plt.xticks(range(1, len(labels) + 1), labels)
        plt.xlabel('cell labels replaced')
        plt.ylabel('weighted Jaccard(noisy, clean)')
        plt.title('Effect of label noise on profiles (' + EXAMPLE + ')')
        plt.tight_layout()
        plt.savefig(FIG_FOLDER + '/noise_effect.png', dpi=130)
        plt.show()

    # plot one cell, its 25 neighbors and its profile
    # the cell closest to the middle of sample 0
    rows0 = np.flatnonzero(samples == 0)
    middle = coords[rows0].mean(axis=0)
    cell = rows0[np.argmin(((coords[rows0] - middle) ** 2).sum(axis=1))]
    dist, nbr = cKDTree(coords[rows0]).query(coords[cell], k=N_NEIGHBORS + 1)
    neighbors = rows0[nbr[1:]]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    near = (np.abs(coords[rows0, 0] - coords[cell, 0]) < 6) & (np.abs(coords[rows0, 1] - coords[cell, 1]) < 6)
    ax[0].scatter(coords[rows0[near], 0], coords[rows0[near], 1], c=types[rows0[near]], cmap='tab10', vmin=-0.5, vmax=9.5, s=40)
    ax[0].scatter(coords[neighbors, 0], coords[neighbors, 1], facecolors='none', edgecolors='black', s=90, label='25 neighbors')
    ax[0].scatter([coords[cell, 0]], [coords[cell, 1]], marker='*', c='black', s=250, label='the cell')
    ax[0].set_aspect('equal')
    ax[0].legend(fontsize=8)
    ax[0].set_title('one cell and its 25 nearest other cells')
    ax[1].bar(range(N_TYPES), profiles[cell])
    ax[1].set_xticks(range(N_TYPES))
    ax[1].set_xticklabels(['type' + str(d) for d in range(N_TYPES)], rotation=45)
    ax[1].set_ylabel('fraction of the 25 neighbors')
    ax[1].set_title('its profile (adds to ' + str(round(float(profiles[cell].sum()), 3)) + ')')
    plt.tight_layout()
    plt.savefig(FIG_FOLDER + '/profile_example.png', dpi=130)
    plt.show()

    counts_by_hand = np.bincount(types[neighbors], minlength=N_TYPES)
    print('counted from the plot:', counts_by_hand, ' saved profile x 25:', np.rint(profiles[cell] * 25).astype(int))
