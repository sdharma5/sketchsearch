"""Shaker's part: hexagonal ring profiles, which record where the cell types lie around a cell
as well as how many there are. arrangement_test() is the main result and needs no data.
region_test(), cost() and fast_search() use the simulated tissues. run() goes through all of it in order."""

from . import config
from .shared import *

FOLDER = config.FOLDER


# 2. Settings
# - A neighborhood profile counts the cell types among the 25 nearest neighbors, so two neighborhoods with the same composition but a different arrangement get the same profile. Here each cell is surrounded by a hexagonal grid of 19 bins in three rings, scaled by its distance to its 6th nearest neighbor (d6), and the cell types are counted in each bin.
# - Five profile types are compared (section 5). The main one is Rings with direction, `D h=d6 equal`.
# - The arrangement test builds its own test neighborhoods with a known layout (section 8), so it needs no data. Region agreement, cost and the fast search use the simulated tissues from the tissues and splits steps.
# - Everything uses 10 cell types and synthetic data. Results go to `results/synthetic/hexagon/`.
import numpy as np
import csv
import os
import time
from scipy.spatial import cKDTree

SPLIT = config.SPLIT   # 'val' while tuning, 'test' only at the end, set in config.py

N_TYPES = 10        # type0 ... type9
N_NEIGHBORS = 25    # cells in each neighborhood
TOP = 10            # how many results to return

# the grid
H_FACTORS = [1.0, 1.5]   # bin size h = factor x d6
MAX_RING = 2             # rings 0, 1, 2
N_INNER = 8              # Shells: the nearest 8 cells ...
N_OUTER = 17             # ... and the next 17
N_SLOTS = 8              # ring 0, the six bins of ring 1, ring 2
WEIGHTINGS = ['total', 'equal']   # every cell weighs the same, or each ring is weighted equally
RING1_ORDER = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]   # ring-1 bins, counter-clockwise from +x
TIE_TOL = 1e-12          # scores closer than this count as tied
SUM_TOL = 1e-12          # how far a profile's sum may be from 1
SQ3 = np.sqrt(3.0)

# the test neighborhoods
CONTROL_SEEDS = [0, 1, 2]
LAYOUTS = ['core', 'halves', 'mixed']
RECIPES = [5, 8, 12]     # type-A cells among the 25 nearest
TYPE_A = 0               # the type-A cells
TYPE_OTHER = 1           # every other cell while building, then given one of the 9 other types at random
N_COPIES = 200           # neighborhoods per layout and number of type-A cells
N_INDEX = 120            # index
N_VAL = 40               # validation queries
N_TEST = 40              # test queries
JITTER = 0.2             # cells move by up to 0.2 x spacing on each axis (as in SimSpace)
GRID_HALF = 16           # the grid runs from -16 to 16 spacings before cutting
MARGIN = 1.0             # extra spacings kept beyond the furthest ring-2 corner
GAP_TOL = 1e-9           # smallest gap allowed between two ranked distances
SPACING = 1.4723         # cell spacing that matches the simulated tissue (check() works it out again)
CALIB_SEED = 999         # random seed of the grid used to work out the spacing
REPAINT_SEED = 1010      # random seed for the types of the other cells
WRONG_SEED = 42          # random seed for picking the cells with a wrong label
NEW_TYPE_SEED = 4242     # random seed for the wrong type each picked cell gets

# the simulated tissue
REGION_DATASETS = ['n10000_seed0', 'n10000_seed1', 'n10000_seed2']
CONDITIONS = [('clean', 0, ''), ('noise10', 10, '_noise10')]
COST_DATASET = 'n10000_seed0'
N_REPEATS = 3            # build timings: median of 3 runs
FAST_SETTINGS = {1: {'nprobe': 8, 'n_cand': 50},      # the comparison step's FAISS setting
                 2: {'nprobe': 16, 'n_cand': 100}}    # the one in the report
FAST_DATASETS = REGION_DATASETS + ['n100000_seed0', 'n100000_seed1', 'n100000_seed2']

# names in the code and in the report
DESCRIPTIONS = ['C', 'S', 'C-big h=d6', 'R h=d6 equal', 'D h=d6 equal']
ALL_SETTINGS = ['C', 'S', 'C-big h=d6', 'C-big h=1.5d6', 'R h=d6 total', 'R h=d6 equal', 'R h=1.5d6 total',
                'R h=1.5d6 equal', 'D h=d6 total', 'D h=d6 equal', 'D h=1.5d6 total', 'D h=1.5d6 equal']
SHOW = {'C': 'Counting', 'S': 'Shells', 'C-big h=d6': 'Counting-big', 'R h=d6 equal': 'Rings',
        'D h=d6 equal': 'Rings with direction', 'C-big h=1.5d6': 'Counting-big 1.5d6',
        'R h=d6 total': 'Rings d6 by cell', 'R h=1.5d6 total': 'Rings 1.5d6 by cell',
        'R h=1.5d6 equal': 'Rings 1.5d6 by ring', 'D h=d6 total': 'Rings with direction d6 by cell',
        'D h=1.5d6 total': 'Rings with direction 1.5d6 by cell',
        'D h=1.5d6 equal': 'Rings with direction 1.5d6 by ring'}
BASELINE = {'S': 'C', 'R h=d6 equal': 'C-big h=d6', 'D h=d6 equal': 'C-big h=d6'}   # what each gain is measured against

DATA_FOLDER = FOLDER + '/data'
RESULTS = FOLDER + '/results/synthetic'
OUT_FOLDER = RESULTS + '/hexagon'
FIG_FOLDER = OUT_FOLDER + '/figures'
os.makedirs(FIG_FOLDER, exist_ok=True)

# the fast search only runs if faiss is installed
try:
    import faiss
    faiss.omp_set_num_threads(1)       # one thread, same as everyone else
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False
    print('faiss not installed, skipping the fast search')


# 3. The hexagon grid
# - Pointy-top hexagons (one corner points straight up), lined up with the x and y axes.
# - Bin size h = distance from a bin's middle to any of its corners. Bin (0, 0) is centered on the center cell.
# - Ring of a bin = how many bin steps it is from bin (0, 0): ring 0 is 1 bin, ring 1 is 6, ring 2 is 12. Neighboring bin middles are sqrt(3) x h apart.
# - Each cell's bin is stored as a slot: 0 = ring 0, 1 to 6 = the ring-1 bins counter-clockwise from the one to the right (+x), 7 = ring 2, -1 = outside the grid.
# which bin each point falls in, as axial numbers (q, r), with the usual cube rounding
def hex_axial(xy, h):
    x = xy[:, 0] / h
    y = xy[:, 1] / h
    q = SQ3 / 3.0 * x - y / 3.0
    r = 2.0 / 3.0 * y
    s = -q - r
    rq = np.round(q)
    rr = np.round(r)
    rs = np.round(s)
    dq = np.abs(rq - q)
    dr = np.abs(rr - r)
    ds = np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq = np.where(fix_q, -rr - rs, rq)
    rr = np.where(fix_r, -rq - rs, rr)
    return rq.astype(np.int64), rr.astype(np.int64)

# ring number of the bin each point falls in
def hex_ring(xy, h):
    q, r = hex_axial(xy, h)
    return np.maximum(np.maximum(np.abs(q), np.abs(r)), np.abs(q + r))

# x, y of the middle of bin (q, r)
def hex_middle(q, r, h):
    return h * SQ3 * (q + r / 2.0), h * 1.5 * r

# every bin (q, r) in rings 0 to max_ring
def hexes_up_to(max_ring):
    out = []
    for q in range(-max_ring, max_ring + 1):
        for r in range(-max_ring, max_ring + 1):
            if max(abs(q), abs(r), abs(q + r)) <= max_ring:
                out.append((q, r))
    return out

# distance from the center to the furthest corner of the grid, so every point of the grid is at most this far
def rings_max_radius(h, max_ring=MAX_RING):
    corner_angles = np.radians(30.0 + 60.0 * np.arange(6))
    best = 0.0
    for q, r in hexes_up_to(max_ring):
        mx, my = hex_middle(q, r, h)
        cx = mx + h * np.cos(corner_angles)
        cy = my + h * np.sin(corner_angles)
        best = max(best, float(np.hypot(cx, cy).max()))
    return best

RMAX_PER_H = rings_max_radius(1.0)   # the grid's reach when h = 1; it grows in step with h

# lookup table from a ring-1 bin (q, r) to its slot 1 to 6
def ring1_slot_table():
    table = np.full(9, -1, dtype=np.int64)
    for k in range(6):
        q, r = RING1_ORDER[k]
        table[(q + 1) * 3 + (r + 1)] = 1 + k
    return table

SLOT_OF_RING1 = ring1_slot_table()

# slot (0 to 7, or -1 outside the grid) of each point, given where it is from its own center and that center's h
def hex_slots(rel_xy, h_per_row):
    q, r = hex_axial(rel_xy / h_per_row[:, None], 1.0)
    ring = np.maximum(np.maximum(np.abs(q), np.abs(r)), np.abs(q + r))
    slot = np.full(len(q), -1, dtype=np.int64)
    slot[ring == 0] = 0
    one = ring == 1
    slot[one] = SLOT_OF_RING1[(q[one] + 1) * 3 + (r[one] + 1)]
    slot[ring == 2] = N_SLOTS - 1
    return slot


# 4. Counting cells per bin
# Every count is built from pairs (center number, where the other cell is, type of the other cell), with the center cell left out. Counting per ring is done a second way, straight from `hex_ring`, so the checks can compare two separate routes.
# (n_centers, 8, T) counts per slot
def count_by_slot(center, slot, types, n_centers, n_types):
    keep = slot >= 0
    key = (center[keep] * N_SLOTS + slot[keep]) * n_types + types[keep]
    out = np.bincount(key, minlength=n_centers * N_SLOTS * n_types)
    return out.reshape(n_centers, N_SLOTS, n_types)

# (n_centers, 3, T) counts per ring, worked out with hex_ring and not from the slots
def count_by_ring(center, rel_xy, h_per_row, types, n_centers, n_types):
    ring = hex_ring(rel_xy / h_per_row[:, None], 1.0)
    keep = ring <= MAX_RING
    key = (center[keep] * (MAX_RING + 1) + ring[keep]) * n_types + types[keep]
    out = np.bincount(key, minlength=n_centers * (MAX_RING + 1) * n_types)
    return out.reshape(n_centers, MAX_RING + 1, n_types)

# rows of the n cells nearest to the center cell (row 0), nearest first, plus every distance from the center
def nearest_rows(xy, n=N_NEIGHBORS):
    dist = np.hypot(xy[:, 0] - xy[0, 0], xy[:, 1] - xy[0, 1])
    order = np.argsort(dist[1:], kind='stable') + 1
    return order[:n], dist


# 5. The five profile types
# | name in the report | in the code | numbers | what it counts |
# |---|---|---|---|
# | Counting | `C` | T | each type among the 25 nearest cells (the usual profile) |
# | Shells | `S` | 2T | each type among the nearest 8 cells, and among the next 17 |
# | Counting-big | `C-big h=d6` | T | each type over every cell in the grid, no rings |
# | Rings | `R h=d6 equal` | 3T | each type in ring 0, ring 1 and ring 2 |
# | Rings with direction | `D h=d6 equal` | 8T | ring 0, each of the 6 bins of ring 1, and ring 2 |
#
# Ring weighting: `total` divides every count by the total over the grid, so every cell weighs the same. `equal` divides each ring by its own total and by the number of rings that are not empty, so each ring makes up one third of the profile (an empty ring's share goes to the others). In D the six ring-1 bins share ring 1's third.
#
# C and S are kept as uint8 counts, like the rest of the project (weighted Jaccard of counts = weighted Jaccard of counts / 25). C-big, R and D are float64 profiles, because their totals differ from cell to cell.
# 'd6' or '1.5d6'
def h_label(f):
    if f == 1.0:
        return 'd6'
    return f'{f:g}d6'

# every profile type we compare, in report order
def description_list():
    reps = [{'name': 'C', 'kind': 'C', 'h_factor': None, 'weighting': None},
            {'name': 'S', 'kind': 'S', 'h_factor': None, 'weighting': None}]
    for f in H_FACTORS:
        reps.append({'name': 'C-big h=' + h_label(f), 'kind': 'Cbig', 'h_factor': f, 'weighting': None})
    for kind in ['R', 'D']:
        for f in H_FACTORS:
            for wt in WEIGHTINGS:
                reps.append({'name': kind + ' h=' + h_label(f) + ' ' + wt, 'kind': kind,
                             'h_factor': f, 'weighting': wt})
    return reps

# how many numbers one profile has
def n_features(kind, n_types):
    per_type = {'C': 1, 'S': 2, 'Cbig': 1, 'R': 3, 'D': N_SLOTS}
    return per_type[kind] * n_types

# Counting: (n, T) counts / 25
def profile_c(c_counts):
    return c_counts / float(N_NEIGHBORS)

# Shells: (n, 2, T) counts -> (n, 2T) / 25
def profile_s(s_counts):
    return s_counts.reshape(len(s_counts), -1) / float(N_NEIGHBORS)

# Counting-big: every cell of the grid, no rings
def profile_cbig(slot_counts):
    tot = slot_counts.sum(axis=(1, 2)).astype(np.float64)
    if np.any(tot == 0):
        print('ERROR: a center has no cells in rings 0-2')
    return slot_counts.sum(axis=1) / tot[:, None]

# Rings (n, 3T) or Rings with direction (n, 8T) from the slot counts (n, 8, T)
def profile_rd(slot_counts, kind, weighting):
    n = len(slot_counts)
    # the three rings, ring 1 kept as its 6 bins
    parts = [slot_counts[:, 0:1, :], slot_counts[:, 1:7, :], slot_counts[:, 7:8, :]]
    if kind == 'R':
        parts = [p.sum(axis=1, keepdims=True) for p in parts]
    ring_tot = np.stack([p.sum(axis=(1, 2)) for p in parts], axis=1).astype(np.float64)   # (n, 3)
    if weighting == 'total':
        tot = ring_tot.sum(axis=1)
        if np.any(tot == 0):
            print('ERROR: a center has no cells in rings 0-2')
        scale = np.repeat(1.0 / tot[:, None], 3, axis=1)
    else:
        n_full = (ring_tot > 0).sum(axis=1).astype(np.float64)
        if np.any(n_full == 0):
            print('ERROR: a center has no cells in rings 0-2')
        scale = np.zeros_like(ring_tot)
        ok = ring_tot > 0
        scale[ok] = 1.0 / (ring_tot * n_full[:, None])[ok]
    out = []
    for k in range(3):
        out.append(parts[k] * scale[:, k][:, None, None])
    return np.concatenate(out, axis=1).reshape(n, -1)

# every profile type as a profile that sums to 1, from counts = {'C': (n, T), 'S': (n, 2, T), 'slots': {f: (n, 8, T)}}
def make_profiles(counts, n_types):
    prof = {}
    for rep in description_list():
        kind = rep['kind']
        if kind == 'C':
            p = profile_c(counts['C'])
        elif kind == 'S':
            p = profile_s(counts['S'])
        elif kind == 'Cbig':
            p = profile_cbig(counts['slots'][rep['h_factor']])
        else:
            p = profile_rd(counts['slots'][rep['h_factor']], kind, rep['weighting'])
        if p.shape[1] != n_features(kind, n_types):
            print('ERROR:', rep['name'], 'has', p.shape[1], 'numbers per profile')
        prof[rep['name']] = np.ascontiguousarray(p, dtype=np.float64)
    return prof

# the arrays the search runs on: C and S as uint8 counts, the rest as float64 profiles
def stored_profiles(counts, n_types):
    prof = make_profiles(counts, n_types)
    out = {}
    for rep in description_list():
        if rep['kind'] == 'C':
            out[rep['name']] = counts['C'].astype(np.uint8)
        elif rep['kind'] == 'S':
            out[rep['name']] = counts['S'].reshape(len(counts['S']), -1).astype(np.uint8)
        else:
            out[rep['name']] = prof[rep['name']]
    return out


# 6. Similarity
# Weighted Jaccard, Yash's `weighted_jaccard_many`, for every profile type. Rotating a neighborhood by 60 degrees moves each ring-1 bin to the next one, so two D profiles are compared at the 6 rotations of ring 1 and the best score is kept.
# the 6 rotations of a D profile: the ring-1 bins moved round by 0 to 5 places
def d_turns(q, n_types):
    blocks = q.reshape(N_SLOTS, n_types)
    out = []
    for k in range(6):
        b = blocks.copy()
        b[1:7] = np.roll(blocks[1:7], k, axis=0)
        out.append(b.ravel())
    return out

# exact similarity of one query to every row of many (best of the 6 rotations for D)
def scores_for(kind, q, many, many_sums, n_types):
    if kind != 'D':
        return weighted_jaccard_many(q, many, many_sums)
    best = None
    for qt in d_turns(q, n_types):
        s = weighted_jaccard_many(qt, many, many_sums)
        if best is None:
            best = s
        else:
            best = np.maximum(best, s)
    return best


# 7. Layout agreement
# Share of the 10 best matches that have the query's layout. Matches scoring above the 10th best each count fully. Matches tied with the 10th best share the slots that are left: each slot is filled by one of them at random, so the expected number with the query's layout is (slots left) x (share of the tied group with that layout).
# expected share of the top k with the query's layout, ties shared out
def arrangement_agreement(scores, index_layout, query_layout, k=TOP, tol=TIE_TOL):
    scores = np.asarray(scores, dtype=np.float64)
    same = (np.asarray(index_layout) == query_layout)
    kth = np.sort(scores)[::-1][k - 1]
    above = scores > kth + tol
    tied = np.abs(scores - kth) <= tol
    n_above = int(above.sum())
    slots = k - n_above
    expected = float(same[above].sum()) + slots * float(same[tied].mean())
    return expected / k


# 8. Test neighborhoods
# For each seed, 1,800 neighborhoods: 3 layouts x 3 numbers of type-A cells (5, 8 or 12) x 200. Each one is a square grid around a center cell, rotated by a random angle, every cell moved by a small random jitter, and the center moved to (0, 0). Then the center's 25 nearest cells are found (center left out) and k of them become type-A cells:
# - core: the k nearest to the center,
# - halves: the k furthest to one side of a straight line through the center at a random angle,
# - mixed: k chosen at random.
#
# So every neighborhood with k type-A cells has the same counts, and counting cannot tell the layouts apart. Every other cell first gets a placeholder type; `repaint` then gives each one of the nine other types at random. Cells are kept out to the furthest corner of the grid at h = 1.5 x d6, plus one spacing, so every cell in the grid exists (about 300 cells).
#
# Per layout and number of type-A cells: 120 index, 40 validation and 40 test neighborhoods. Neighborhood IDs are in a random order, so breaking ties by the smaller ID favors no layout.
# grid points from -GRID_HALF to GRID_HALF, with (0, 0) first
def base_grid():
    g = np.arange(-GRID_HALF, GRID_HALF + 1)
    gx, gy = np.meshgrid(g, g)
    xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    first = np.flatnonzero((xy[:, 0] == 0) & (xy[:, 1] == 0))[0]
    order = np.concatenate([[first], np.delete(np.arange(len(xy)), first)])
    return xy[order]

# which of the 25 nearest cells (nearest first) become A, and the line angle (halves only)
def pick_a_cells(near_xy, k_a, layout, rng):
    if layout == 'core':
        return np.arange(k_a), np.nan
    if layout == 'halves':
        angle = rng.uniform(0.0, 2.0 * np.pi)
        side = near_xy[:, 0] * np.cos(angle) + near_xy[:, 1] * np.sin(angle)
        return np.argsort(-side, kind='stable')[:k_a], angle
    return np.sort(rng.choice(N_NEIGHBORS, size=k_a, replace=False)), np.nan

# one neighborhood: rotate, jitter, move the center to (0, 0), find the 25 nearest, set the types, cut to the grid
def make_patch(grid, spacing, k_a, layout, rng):
    angle = rng.uniform(0.0, 2.0 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    xy = grid * spacing
    xy = np.column_stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]])
    xy = xy + rng.uniform(-JITTER, JITTER, size=xy.shape) * spacing
    xy = xy - xy[0]
    dist = np.hypot(xy[:, 0], xy[:, 1])
    order = np.concatenate([[0], np.argsort(dist[1:], kind='stable') + 1])   # rows come out nearest first
    xy = xy[order]
    dist = dist[order]
    d6 = float(dist[6])
    near = xy[1:N_NEIGHBORS + 1]
    chosen, line_angle = pick_a_cells(near, k_a, layout, rng)
    types = np.full(len(xy), TYPE_OTHER, dtype=np.int8)
    types[1 + chosen] = TYPE_A
    keep_radius = rings_max_radius(max(H_FACTORS) * d6) + MARGIN * spacing
    # the rotated, jittered grid must reach past keep_radius in every direction
    if keep_radius >= (GRID_HALF - JITTER * np.sqrt(2.0)) * spacing:
        print('ERROR: the grid is too small for this neighborhood, raise GRID_HALF')
    keep = dist <= keep_radius
    return {'xy': xy[keep], 'types': types[keep], 'd6': d6, 'rotation': angle,
            'line_angle': line_angle, 'keep_radius': keep_radius}

# all 1800 neighborhoods of one seed, every cell in one array and patch_start[p] where neighborhood p starts
def build_seed(seed, spacing):
    rng = np.random.default_rng(seed)
    grid = base_grid()
    patches = []
    for k_a in RECIPES:
        for layout in LAYOUTS:
            group = []
            for copy in range(N_COPIES):
                p = make_patch(grid, spacing, k_a, layout, rng)
                p['recipe'] = k_a
                p['layout'] = layout
                group.append(p)
            split = np.array(['index'] * N_INDEX + ['val'] * N_VAL + ['test'] * N_TEST)
            split = split[rng.permutation(N_COPIES)]
            for i in range(N_COPIES):
                group[i]['split'] = str(split[i])
            patches.extend(group)
    # IDs in a random order, so breaking ties by the smaller ID favors no layout
    order = rng.permutation(len(patches))
    patches = [patches[i] for i in order]
    lengths = np.array([len(p['xy']) for p in patches])
    ctrl = {
        'positions': np.concatenate([p['xy'] for p in patches]).astype(np.float64),
        'cell_types': np.concatenate([p['types'] for p in patches]).astype(np.int8),
        'patch_start': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        'ids': np.arange(len(patches), dtype=np.int64),
        'layout': np.array([p['layout'] for p in patches]),
        'recipe': np.array([p['recipe'] for p in patches], dtype=np.int64),
        'split': np.array([p['split'] for p in patches]),
        'd6': np.array([p['d6'] for p in patches]),
        'rotation': np.array([p['rotation'] for p in patches]),
        'line_angle': np.array([p['line_angle'] for p in patches]),
        'keep_radius': np.array([p['keep_radius'] for p in patches]),
    }
    return ctrl

# positions (center at 0, 0, in row 0) and types of the cells of neighborhood p
def patch_cells(ctrl, p):
    a = ctrl['patch_start'][p]
    b = ctrl['patch_start'][p + 1]
    return ctrl['positions'][a:b], ctrl['cell_types'][a:b]

# every cell that is not type A gets one of the types 1 .. n_types-1, each equally likely
def repaint(ctrl, seed, n_types):
    out = dict(ctrl)
    types = ctrl['cell_types'].astype(np.int8).copy()
    rng = np.random.default_rng([REPAINT_SEED, seed])
    other = types != TYPE_A
    types[other] = rng.integers(1, n_types, size=int(other.sum())).astype(np.int8)
    out['cell_types'] = types
    return out

# a copy in which pct% of the labels of the listed neighborhoods (center cell excepted) get another type at random
def make_wrong(ctrl, patches, seed, n_types, pct):
    out = dict(ctrl)
    types = ctrl['cell_types'].astype(np.int8).copy()
    rng = np.random.default_rng([WRONG_SEED, seed])
    picked = []
    for p in patches:
        a = ctrl['patch_start'][p]
        b = ctrl['patch_start'][p + 1]
        n_other = b - a - 1
        k = int(round(pct / 100.0 * n_other))
        picked.append(a + 1 + rng.choice(n_other, size=k, replace=False))
    picked = np.concatenate(picked)
    shift = np.random.default_rng([NEW_TYPE_SEED, seed]).integers(1, n_types, size=len(picked))
    types[picked] = ((types[picked].astype(np.int64) + shift) % n_types).astype(np.int8)
    out['cell_types'] = types
    return out, len(picked)

# counts of the listed neighborhoods: C, S, slots and rings for each h, and the d6 used
def control_counts(ctrl, patches):
    n = len(patches)
    t = N_TYPES
    c = np.zeros((n, t), dtype=np.int64)
    s = np.zeros((n, 2, t), dtype=np.int64)
    rel = []
    typ = []
    cen = []
    for i in range(n):
        xy, types = patch_cells(ctrl, patches[i])
        near, _ = nearest_rows(xy)
        types = types.astype(np.int64)
        c[i] = np.bincount(types[near], minlength=t)
        s[i, 0] = np.bincount(types[near[:N_INNER]], minlength=t)
        s[i, 1] = np.bincount(types[near[N_INNER:N_INNER + N_OUTER]], minlength=t)
        # row 0 is the center cell, left out
        rel.append(xy[1:] - xy[0])
        typ.append(types[1:])
        cen.append(np.full(len(xy) - 1, i, dtype=np.int64))
    rel = np.concatenate(rel)
    typ = np.concatenate(typ)
    cen = np.concatenate(cen)
    d6 = ctrl['d6'][patches]
    slots = {}
    rings = {}
    for f in H_FACTORS:
        h_row = (f * d6)[cen]
        slots[f] = count_by_slot(cen, hex_slots(rel, h_row), typ, n, t)
        rings[f] = count_by_ring(cen, rel, h_row, typ, n, t)
    return {'C': c, 'S': s, 'slots': slots, 'rings': rings, 'd6': d6}

# slot counts of the listed neighborhoods after rotating every cell by angle (radians) about the center
def turned_control_slots(ctrl, patches, angle, f):
    co, si = np.cos(angle), np.sin(angle)
    n = len(patches)
    rel = []
    typ = []
    cen = []
    for i in range(n):
        xy, types = patch_cells(ctrl, patches[i])
        d = xy[1:] - xy[0]
        rel.append(np.column_stack([co * d[:, 0] - si * d[:, 1], si * d[:, 0] + co * d[:, 1]]))
        typ.append(types[1:].astype(np.int64))
        cen.append(np.full(len(d), i, dtype=np.int64))
    rel = np.concatenate(rel)
    cen = np.concatenate(cen)
    h_row = (f * ctrl['d6'][patches])[cen]
    return count_by_slot(cen, hex_slots(rel, h_row), np.concatenate(typ), n, N_TYPES)


# 9. The simulated tissue
# The profiles are rebuilt from `coords.npy`, `cell_types.npy` and `samples.npy`, using only the cells of the center's own sample, with the center left out. The queries are the `SPLIT` query IDs of `split.json`, sorted by ID as in Yash's `apply_split`. The other query group's samples are never used.
# read the files the grid needs from one dataset folder
def load_tissue(name):
    folder = DATA_FOLDER + '/' + name
    data = {'name': name}
    for key in ['coords', 'cell_types', 'regions', 'samples', 'ids']:
        data[key] = np.load(folder + '/' + key + '.npy')
    return data

# rows of the index cells (index samples) and of the queries
def tissue_rows(data, split):
    index_rows = np.flatnonzero(np.isin(data['samples'], split['index_samples']))
    wanted = np.array(split[SPLIT + '_query_ids'], dtype=np.int64)
    query_rows = np.flatnonzero(np.isin(data['ids'], wanted))
    if len(query_rows) != len(wanted):
        print('ERROR: split.json lists', SPLIT, 'query IDs that are not in the data')
    query_rows = query_rows[np.argsort(data['ids'][query_rows])]          # sort queries by ID
    other = 'test' if SPLIT == 'val' else 'val'
    used = set(np.unique(data['samples'][np.concatenate([index_rows, query_rows])]).tolist())
    if used & set(split[other + '_samples']):
        print('ERROR: a', other, 'sample slipped into the index or query rows')
    return index_rows, query_rows

# counts for the cells in rows; parts picks what to build: 'C', 'S', 'slots' and 'rings' (for the checks)
def tissue_counts(data, rows, parts=('C', 'S', 'slots'), h_factors=None):
    if h_factors is None:
        h_factors = H_FACTORS
    n_types = int(data['cell_types'].max()) + 1
    n = len(rows)
    xy_all = data['coords']
    types_all = data['cell_types'].astype(np.int64)
    out = {'C': None, 'S': None, 'slots': {}, 'rings': {}, 'd6': np.zeros(n), 'n_types': n_types}
    if 'C' in parts:
        out['C'] = np.zeros((n, n_types), dtype=np.int64)
    if 'S' in parts:
        out['S'] = np.zeros((n, 2, n_types), dtype=np.int64)
    want_hex = ('slots' in parts) or ('rings' in parts)
    pair_cen = []
    pair_rel = []
    pair_typ = []
    for smp in np.unique(data['samples'][rows]):
        own = np.flatnonzero(data['samples'] == smp)           # every cell of this sample
        pos = np.flatnonzero(data['samples'][rows] == smp)     # our centers in this sample
        xy = xy_all[own]
        typ = types_all[own]
        tree = cKDTree(xy)
        center_xy = xy_all[rows[pos]]
        dist, nb = tree.query(center_xy, k=N_NEIGHBORS + 1)
        local = np.searchsorted(own, rows[pos])                 # the center's place in own
        if not np.array_equal(nb[:, 0], local):
            print('ERROR: the nearest cell of a center is not the center itself')
        near = nb[:, 1:]                                        # center left out, nearest first
        out['d6'][pos] = dist[:, 6]
        if out['C'] is not None:
            for k in range(n_types):
                out['C'][pos, k] = (typ[near] == k).sum(axis=1)
        if out['S'] is not None:
            for k in range(n_types):
                out['S'][pos, 0, k] = (typ[near[:, :N_INNER]] == k).sum(axis=1)
                out['S'][pos, 1, k] = (typ[near[:, N_INNER:]] == k).sum(axis=1)
        if want_hex:
            # every cell within reach of the biggest grid
            radius = RMAX_PER_H * max(h_factors) * dist[:, 6] * (1.0 + 1e-9)
            lists = tree.query_ball_point(center_xy, r=radius)
            lens = np.array([len(x) for x in lists])
            flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
            cen_local = np.repeat(np.arange(len(pos)), lens)
            other = flat != local[cen_local]                    # leave the center out
            flat = flat[other]
            cen_local = cen_local[other]
            pair_cen.append(pos[cen_local])
            pair_rel.append(xy[flat] - center_xy[cen_local])
            pair_typ.append(typ[flat])
    if want_hex:
        cen = np.concatenate(pair_cen)
        rel = np.concatenate(pair_rel)
        typ = np.concatenate(pair_typ)
        for f in h_factors:
            h_row = f * out['d6'][cen]
            if 'slots' in parts:
                out['slots'][f] = count_by_slot(cen, hex_slots(rel, h_row), typ, n, n_types)
            if 'rings' in parts:
                out['rings'][f] = count_by_ring(cen, rel, h_row, typ, n, n_types)
    return out

# True where the grid at h = f x d6 lies fully inside the bounding box of the center's own sample
def interior_mask(data, rows, d6, f):
    out = np.zeros(len(rows), dtype=bool)
    for smp in np.unique(data['samples'][rows]):
        own = data['coords'][data['samples'] == smp]
        lo = own.min(axis=0)
        hi = own.max(axis=0)
        pos = np.flatnonzero(data['samples'][rows] == smp)
        xy = data['coords'][rows[pos]]
        room = np.minimum(np.minimum(xy[:, 0] - lo[0], hi[0] - xy[:, 0]),
                          np.minimum(xy[:, 1] - lo[1], hi[1] - xy[:, 1]))
        out[pos] = room >= RMAX_PER_H * f * d6[pos]
    return out


# 10. Fast search
# Comparing 6 rotations against every profile is slow for big indexes. FAISS (IVF with an IndexFlatL2 quantizer and sqrt(n) clusters, one thread, as in the comparison step) first returns, for each of the query's 6 rotations, the nearest profiles by straight-line distance. Only this pooled candidate set gets the exact 6-rotation score. The comparison step's `build_faiss` is fixed at 10 numbers per profile, so the grid has its own, which reads the number from the data.
# faiss inverted file index on the profiles
def build_faiss(profiles, nprobe):
    x = np.ascontiguousarray(profiles.astype(np.float32))
    dim = x.shape[1]
    nlist = max(1, int(np.sqrt(len(x))))           # number of FAISS clusters
    quantizer = faiss.IndexFlatL2(dim)
    ivf = faiss.IndexIVFFlat(quantizer, dim, nlist)
    ivf.train(x)
    ivf.add(x)
    ivf.nprobe = nprobe
    return {'ivf': ivf, 'quantizer': quantizer}

# size of the faiss index: each vector and its 8-byte ID, plus the group centers
def faiss_bytes(built):
    ivf = built['ivf']
    return ivf.ntotal * (ivf.d * 4 + 8) + ivf.nlist * ivf.d * 4

# pooled candidate set of the 6 rotations of q, repeats removed
def fast_candidates(built, q, n_types, n_cand):
    turns = np.ascontiguousarray(np.vstack(d_turns(q, n_types)).astype(np.float32))
    dist, rows = built['ivf'].search(turns, n_cand)
    rows = rows[rows >= 0]                          # -1 means nothing found
    return np.unique(rows)


# 11. The arrangement test
# Each query is scored by exact search against the 1,080 index neighborhoods of its seed, and marked by its layout agreement (section 7). Picking matches at random gives 0.333. The table is the mean of the three seeds, with the lowest and highest seed, for the test and the validation queries.
#
# Options:
# - `wrong=10`: 10% of the cell labels of every index and query neighborhood (center cell excepted) get another type at random.
# - `fast=True`: also searches Rings with direction with the fast search (16 clusters, 100 per rotation) on the validation queries and compares it with exact search.
# - `all_settings=True`: also scores bin size 1.5 x d6 and the "every cell weighs the same" weighting.
# - `quick=True`: seed 0 only, for trying things out.
#
# Saves `arrangement_types10[_wrong10][_fast][_all][_quick].txt` and a matching `_per_query.csv`.
# Rings with direction: fast search (FAISS candidate set, then exact score) against exact search
def fast_check(ctrl, patches, stored, n_types):
    split = ctrl['split'][patches]
    index = np.flatnonzero(split == 'index')
    queries = np.flatnonzero(split != 'index')
    prof = stored['D h=d6 equal']
    ip = np.ascontiguousarray(prof[index])
    qp = np.ascontiguousarray(prof[queries])
    ids = ctrl['ids'][patches][index]
    layout_i = ctrl['layout'][patches][index]
    layout_q = ctrl['layout'][patches][queries]
    sums = ip.sum(axis=1, dtype=np.float64)
    built = build_faiss(ip, FAST_SETTINGS[2]['nprobe'])
    last = {}

    def exact(i):
        scores = scores_for('D', qp[i], ip, sums, n_types)
        best = top10(scores, ids)
        last['e'] = scores
        return ids[best], scores[best], len(ids)

    def fast(i):
        cand = fast_candidates(built, qp[i], n_types, FAST_SETTINGS[2]['n_cand'])
        scores = scores_for('D', qp[i], ip[cand], sums[cand], n_types)
        best = top10(scores, ids[cand])
        last['f'] = scores
        last['c'] = cand
        return ids[cand[best]], scores[best], len(cand)

    qids = ctrl['ids'][patches][queries]
    reference = run_queries(exact, qids)
    results = run_queries(fast, qids)
    per_query = evaluate(reference, results)
    share_exact = []
    share_fast = []
    for i in range(len(queries)):
        exact(i)
        share_exact.append(arrangement_agreement(last['e'], layout_i, layout_q[i]))
        fast(i)
        share_fast.append(arrangement_agreement(last['f'], layout_i[last['c']], layout_q[i]))
    return {'same_top10': float(np.mean([p['recall_score'] for p in per_query])),
            'shortlist': float(np.mean([r['n_candidates'] for r in results])),
            'share_exact': float(np.mean(share_exact)), 'share_fast': float(np.mean(share_fast))}

# score every query of one split of one seed, one row per query and profile type
def score_split(ctrl, seed, query_split, n_types, wrong=0, fast=False, names=DESCRIPTIONS):
    patches = np.flatnonzero((ctrl['split'] == 'index') | (ctrl['split'] == query_split))
    n_wrong = 0
    if wrong:
        ctrl, n_wrong = make_wrong(ctrl, patches, seed, n_types, wrong)
    counts = control_counts(ctrl, patches)
    stored = stored_profiles(counts, n_types)
    split = ctrl['split'][patches]
    index = np.flatnonzero(split == 'index')
    queries = np.flatnonzero(split == query_split)
    layout = ctrl['layout'][patches]
    recipe = ctrl['recipe'][patches]
    rows = []
    for rep in description_list():
        if rep['name'] not in names:
            continue
        prof = stored[rep['name']]
        ip = prof[index]
        sums = ip.sum(axis=1, dtype=np.float64)
        for q in queries:
            scores = scores_for(rep['kind'], prof[q], ip, sums, n_types)
            rows.append({'control_seed': seed, 'queries': query_split,
                         'layout': str(layout[q]), 'recipe': int(recipe[q]),
                         'representation': rep['name'],
                         'layout_agreement': arrangement_agreement(scores, layout[index], layout[q])})
    fast_out = None
    if fast:
        fast_out = fast_check(ctrl, patches, stored, n_types)
    return rows, len(index), len(queries), n_wrong, fast_out

# mean over seeds of each seed's mean share, and the lowest and highest seed
def mean_over_seeds(rows, name, split, seeds, layout='all', recipe='all'):
    per_seed = []
    for seed in seeds:
        v = []
        for r in rows:
            if r['representation'] != name or r['queries'] != split or r['control_seed'] != seed:
                continue
            if layout != 'all' and r['layout'] != layout:
                continue
            if recipe != 'all' and r['recipe'] != recipe:
                continue
            v.append(r['layout_agreement'])
        per_seed.append(float(np.mean(v)))
    return float(np.mean(per_seed)), min(per_seed), max(per_seed)

# the whole arrangement test, printed and saved
def arrangement_test(wrong=0, fast=False, all_settings=False, quick=False):
    if fast and not HAVE_FAISS:
        print('faiss not installed, running without the fast search')
        fast = False
    n_types = N_TYPES
    seeds = list(CONTROL_SEEDS)
    if quick:
        seeds = [0]
    names = DESCRIPTIONS
    if all_settings:
        names = ALL_SETTINGS

    start = time.time()
    rows = []
    lines = []
    lines.append(f'Arrangement test with {n_types} cell types' + (' (quick: seed 0 only)' if quick else ''))
    lines.append(f'Type-A cells: type 0, in the known layout. Every other cell: '
                 f'one of the types 1-{n_types - 1} at random, equal chances (seed {REPAINT_SEED}).')
    lines.append('Test neighborhoods built in memory (seeds ' + ', '.join(str(s) for s in seeds)
                 + '), bin size d6, equal weight per ring.')
    if wrong:
        lines.append(f'Wrong labels: {wrong}% of the cell labels of every index and query neighborhood '
                     f'(center cell excepted) get another type at random.')
    lines.append('')
    fast_rows = []
    for seed in seeds:
        ctrl = build_seed(seed, SPACING)
        ctrl = repaint(ctrl, seed, n_types)
        a_cells = int((ctrl['cell_types'] == TYPE_A).sum())
        type_counts = np.bincount(ctrl['cell_types'].astype(np.int64), minlength=n_types)
        lines.append(f"seed {seed}: {len(ctrl['ids'])} neighborhoods, {len(ctrl['cell_types'])} cells, "
                     f"{a_cells} type-A cells; cells per type: " + ' '.join(str(int(c)) for c in type_counts))
        for split in ['val', 'test']:
            r, n_index, n_q, n_wrong, fast_out = score_split(ctrl, seed, split, n_types, wrong,
                                                             fast and split == 'val', names)
            rows.extend(r)
            if n_wrong:
                run_name = 'validation run' if split == 'val' else 'test run'
                lines.append(f'        {run_name}: {n_wrong} labels made wrong')
            if fast_out:
                fast_out['seed'] = seed
                fast_rows.append(fast_out)
        lines.append(f"        index {n_index} neighborhoods; {(ctrl['split'] == 'val').sum()} validation and "
                     f"{(ctrl['split'] == 'test').sum()} test queries")
    lines.append('')

    for split, label in [('test', 'TEST QUERIES'), ('val', 'VALIDATION QUERIES')]:
        lines.append(label + ': layout agreement of the 10 best matches (mean of seeds; [lowest, highest seed])')
        w = max(len(SHOW[name]) for name in names)
        lines.append(f"  {'profile':{w}s} {'overall':22s} {'core':8s} {'halves':8s} {'mixed':8s}   "
                     f"{'5 A':8s} {'8 A':8s} {'12 A':8s}")
        means = {}
        for name in names:
            m, lo, hi = mean_over_seeds(rows, name, split, seeds)
            means[name] = m
            parts = [mean_over_seeds(rows, name, split, seeds, layout=lay)[0] for lay in LAYOUTS]
            amounts = [mean_over_seeds(rows, name, split, seeds, recipe=k)[0] for k in RECIPES]
            lines.append(f'  {SHOW[name]:{w}s} {m:.4f} [{lo:.4f}, {hi:.4f}]  {parts[0]:.4f}   {parts[1]:.4f}   '
                         f'{parts[2]:.4f}     {amounts[0]:.4f}   {amounts[1]:.4f}   {amounts[2]:.4f}')
        lines.append('  gains over the baseline:')
        for name in BASELINE:
            base = BASELINE[name]
            lines.append(f'    {SHOW[name]:{w}s} {means[name]:.4f} - {means[base]:.4f} ({SHOW[base]}) '
                         f'= {means[name] - means[base]:+.4f}')
        lines.append('')
    if fast_rows:
        lines.append('FAST SEARCH, Rings with direction, validation queries (16 clusters, 100 per rotation), per seed:')
        for fr in fast_rows:
            lines.append(f"  seed {fr['seed']}: recall (by score) {fr['same_top10']:.4f}; "
                         f"{fr['shortlist']:.1f} candidates per query; layout agreement exact {fr['share_exact']:.4f}, "
                         f"fast {fr['share_fast']:.4f}")
        mean = {}
        for k in ['same_top10', 'share_exact', 'share_fast']:
            mean[k] = float(np.mean([fr[k] for fr in fast_rows]))
        lines.append(f"  mean: recall (by score) {mean['same_top10']:.4f}; layout agreement exact "
                     f"{mean['share_exact']:.4f}, fast {mean['share_fast']:.4f}")
        lines.append('')
    lines.append(f'Run time: {time.time() - start:.1f} s')

    tag = 'arrangement_types' + str(n_types)
    if wrong:
        tag += '_wrong' + str(wrong)
    if fast:
        tag += '_fast'
    if all_settings:
        tag += '_all'
    if quick:
        tag += '_quick'
    save_lines(OUT_FOLDER + '/' + tag + '.txt', lines)
    save_rows(OUT_FOLDER + '/' + tag + '_per_query.csv', rows)
    print('\n'.join(lines))
    print('saved', OUT_FOLDER + '/' + tag + '.txt')
    return rows


# 12. Figure
# Layout agreement of the 10 best matches by layout of the query, mean of three seeds, error bars from the lowest to the highest seed. Reads the per-query file of the plain arrangement test.
# bar chart of the arrangement test, saved as figures/arrangement_test_types10.png
def plot_arrangement_test():
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colors = ['#4A5A6A', '#E0C58A', '#A6A6A6', '#8DA0CB', '#C0392B']
    path = OUT_FOLDER + '/arrangement_types10_per_query.csv'
    if not os.path.exists(path):
        print('ERROR: no', path, '- run arrangement_test() first')
        return None

    # each seed's mean share for each profile type and layout, test queries
    sums = {}
    f = open(path, 'r', newline='')
    for row in csv.DictReader(f):
        if row['queries'] != 'test':
            continue
        key = (row['representation'], row['layout'], row['control_seed'])
        if key not in sums:
            sums[key] = []
        sums[key].append(float(row['layout_agreement']))
    f.close()
    table = {}
    for name in DESCRIPTIONS:
        for lay in LAYOUTS:
            v = []
            for seed in CONTROL_SEEDS:
                v.append(np.mean(sums[(name, lay, str(seed))]))
            v = np.array(v)
            table[(name, lay)] = (v.mean(), v.min(), v.max())

    style = {'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
             'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
             'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'}
    out = FIG_FOLDER + '/arrangement_test_types10.png'
    with matplotlib.rc_context(style):
        fig, ax = plt.subplots(figsize=(5.2, 2.9))
        w = 0.16
        for i in range(len(DESCRIPTIONS)):
            name = DESCRIPTIONS[i]
            x = np.arange(3) + (i - 2) * w
            m = np.array([table[(name, lay)][0] for lay in LAYOUTS])
            lo = np.array([table[(name, lay)][1] for lay in LAYOUTS])
            hi = np.array([table[(name, lay)][2] for lay in LAYOUTS])
            ax.bar(x, m, w * 0.92, color=colors[i], zorder=2)
            ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt='none', ecolor='#333333', elinewidth=0.7,
                        capsize=1.5, zorder=3)
        ax.axhline(1 / 3, color='#555555', ls='--', lw=0.8, zorder=1)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(['Core', 'Halves', 'Mixed'])
        ax.set_xlabel('Layout of the query')
        ax.set_ylabel('Layout agreement\nof the 10 best matches')
        ax.set_ylim(0, 1.05)
        handles = [Patch(color=colors[i], label=SHOW[DESCRIPTIONS[i]]) for i in range(len(DESCRIPTIONS))]
        handles.append(Line2D([0], [0], color='#555555', ls='--', lw=0.8, label='Guess (1/3)'))
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False,
                  handlelength=1.2, columnspacing=1.2)
        fig.tight_layout()
        fig.savefig(out)
    plt.close(fig)
    print('saved', out)
    return out


# 13. Region agreement on the simulated tissue
# For the 10K datasets, clean and with 10% wrong labels, seeds 0-2: every profile type (both bin sizes) is built from the cell positions, and each query is scored by exact search against every index cell. Region agreement = Yash's `region_agreement`, the share of the 10 best matches from the query's planted region.
#
# Counting rebuilt from positions must give the same region agreement as the exact step, when its results are there. The table also shows interior queries only: queries whose grid lies fully inside their sample, for each bin size.
#
# Saves `simspace_<split>.csv` (team columns plus a few of ours; `region_drop_vs_C` = Counting's region agreement minus the profile type's), `simspace_<split>_per_query.csv` and `simspace_<split>.txt`.
# region agreement of the exact step's weighted search for each dataset (empty if not run yet)
def main_exact_agreement():
    path = RESULTS + '/exact/summary_' + SPLIT + '.csv'
    out = {}
    if not os.path.exists(path):
        print('note:', path, 'not found, so the check against the exact step is skipped')
        return out
    f = open(path, 'r', newline='')
    for r in csv.DictReader(f):
        if r['method'] == 'exact_weighted' and r['reference'] == 'exact_weighted':
            out[r['dataset']] = float(r['region_agreement_mean'])
    f.close()
    return out

# exact search with every profile type on one dataset
def region_dataset(name, reps):
    data = load_tissue(name)
    index_rows, query_rows = tissue_rows(data, load_split(DATA_FOLDER + '/' + name))
    rows = np.concatenate([index_rows, query_rows])
    counts = tissue_counts(data, rows)
    stored = stored_profiles(counts, counts['n_types'])
    n_idx = len(index_rows)
    index = {'ids': data['ids'][index_rows], 'regions': data['regions'][index_rows]}
    q_ids = data['ids'][query_rows]
    q_regions = data['regions'][query_rows]
    interior = {}
    for f in H_FACTORS:
        interior[f] = interior_mask(data, query_rows, counts['d6'][n_idx:], f)
    out = {}
    for rep in reps:
        prof = stored[rep['name']]
        ip = prof[:n_idx]
        qp = prof[n_idx:]
        sums = ip.sum(axis=1, dtype=np.float64)

        def search(i, kind=rep['kind'], ip=ip, qp=qp, sums=sums):
            scores = scores_for(kind, qp[i], ip, sums, counts['n_types'])
            best = top10(scores, index['ids'])
            return index['ids'][best], scores[best], n_idx

        results = run_queries(search, q_ids)
        agree = region_agreement(results, q_regions, index)
        out[rep['name']] = {'agree': np.array(agree, dtype=np.float64),
                            'ms': np.array([r['time_ms'] for r in results])}
    return out, q_ids, interior, n_idx, counts['n_types']

# one row of simspace_<split>.csv
def summary_row(rep, dataset, seed, noise, cond, qset, stat, n_index, n_types, value, drop, ms):
    row = {}
    for c in SUMMARY_COLUMNS:
        row[c] = ''
    method = 'exact_weighted'
    if rep['kind'] == 'D':
        method = 'exact_weighted_best_turn'
    row.update({
        'data_source': 'simspace', 'dataset': dataset, 'split': SPLIT, 'n_index': n_index,
        'n_features': n_features(rep['kind'], n_types), 'seed': seed, 'noise_pct': noise,
        'method': method, 'config': rep['name'], 'reference': 'region', 'k': TOP,
        'region_agreement_mean': value,
    })
    if ms is not None:
        row['n_queries'] = len(ms)
        row['query_ms_median'] = float(np.median(ms))
        row['query_ms_p95'] = float(np.percentile(ms, 95))
        row['candidate_fraction_mean'] = 1.0
    row['representation'] = rep['name']
    row['kind'] = rep['kind']
    row['h_factor'] = '' if rep['h_factor'] is None else rep['h_factor']
    row['weighting'] = rep['weighting'] or ''
    row['condition'] = cond
    row['query_set'] = qset
    row['stat'] = stat
    row['region_drop_vs_C'] = drop
    return row

REGION_COLUMNS = SUMMARY_COLUMNS + ['representation', 'kind', 'h_factor', 'weighting', 'condition', 'query_set',
                                    'stat', 'region_drop_vs_C']

# region agreement of every profile type, all datasets, printed and saved
def region_test():
    lines = []
    say(lines, f'Region agreement@10 on the simulated tissue, 10K, {SPLIT} queries, exact search')
    self_check(lines)
    reps = description_list()
    say(lines, 'bin sizes: ' + ', '.join(h_label(f) for f in H_FACTORS) + f'; {len(reps)} profile types')
    main_exact = main_exact_agreement()

    qsets = ['all'] + ['interior h=' + h_label(f) for f in H_FACTORS]
    # value[cond][qset][profile type] = list over seeds
    value = {}
    n_in = {}
    for cond, noise, suffix in CONDITIONS:
        value[cond] = {}
        n_in[cond] = {}
        for qs in qsets:
            value[cond][qs] = {}
            n_in[cond][qs] = []
            for rep in reps:
                value[cond][qs][rep['name']] = []
    summary = []
    per_query = []
    for cond, noise, suffix in CONDITIONS:
        for seed in range(len(REGION_DATASETS)):
            name = REGION_DATASETS[seed] + suffix
            start = time.perf_counter()
            res, q_ids, interior, n_idx, n_types = region_dataset(name, reps)
            c_all = float(res['C']['agree'].mean())
            if name in main_exact and abs(c_all - main_exact[name]) > 1e-9:
                say(lines, f'ERROR ({name}): C region agreement {c_all:.6f} differs from the exact step '
                           f'{main_exact[name]:.6f}')
            masks = {'all': np.ones(len(q_ids), dtype=bool)}
            for f in H_FACTORS:
                masks['interior h=' + h_label(f)] = interior[f]
            for qs in qsets:
                m = masks[qs]
                n_in[cond][qs].append(int(m.sum()))
                c_val = float(res['C']['agree'][m].mean())
                for rep in reps:
                    v = float(res[rep['name']]['agree'][m].mean())
                    value[cond][qs][rep['name']].append(v)
                    ms = None
                    if qs == 'all':
                        ms = res[rep['name']]['ms']
                    summary.append(summary_row(rep, name, seed, noise, cond, qs, 'value', n_idx, n_types,
                                               v, c_val - v, ms))
            for rep in reps:
                for i in range(len(q_ids)):
                    pq = {'dataset': name, 'condition': cond, 'seed': seed, 'query_id': int(q_ids[i]),
                          'representation': rep['name'],
                          'region_agreement': float(res[rep['name']]['agree'][i]),
                          'query_ms': float(res[rep['name']]['ms'][i])}
                    for f in H_FACTORS:
                        pq['interior_h=' + h_label(f)] = bool(interior[f][i])
                    per_query.append(pq)
            same = ''
            if name in main_exact:
                same = ' (equals the exact step)'
            say(lines, f'{name:22s} done in {time.perf_counter() - start:5.1f} s; C region agreement {c_all:.4f}'
                       + same + '; interior queries: ' + ', '.join(qs + ' ' + str(masks[qs].sum()) for qs in qsets[1:]))
        for qs in qsets:
            c_vals = value[cond][qs]['C']
            for rep in reps:
                vals = value[cond][qs][rep['name']]
                drops = [c_vals[i] - vals[i] for i in range(len(vals))]
                dataset = 'n10000_seeds0-2' + ('_noise10' if noise else '')
                for stat, v in [('mean', np.mean(vals)), ('min', np.min(vals)), ('max', np.max(vals))]:
                    drop = ''
                    if stat == 'mean':
                        drop = float(np.mean(drops))
                    summary.append(summary_row(rep, dataset, '0-2', noise, cond, qs, stat, n_idx, n_types,
                                               float(v), drop, None))

    f = open(OUT_FOLDER + '/simspace_' + SPLIT + '.csv', 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=REGION_COLUMNS, restval='')
    writer.writeheader()
    for row in summary:
        writer.writerow(row)
    f.close()
    save_rows(OUT_FOLDER + '/simspace_' + SPLIT + '_per_query.csv', per_query)

    for qs in qsets:
        per_seed = '; '.join(c[0] + ' ' + '/'.join(str(x) for x in n_in[c[0]][qs]) + ' per seed' for c in CONDITIONS)
        say(lines, f'\nRegion agreement@10, {qs} {SPLIT} queries ({per_seed}): mean over seeds 0-2 [min, max], '
                   f'and drop (Counting minus the profile type) on the same queries')
        say(lines, f"  {'profile':18s} {'clean':>30s} {'10% noise':>30s}")
        for rep in reps:
            cells = ''
            for cond, noise, suffix in CONDITIONS:
                vals = value[cond][qs][rep['name']]
                drop = np.mean(value[cond][qs]['C']) - np.mean(vals)
                cells += f'  {np.mean(vals):.4f} [{np.min(vals):.3f},{np.max(vals):.3f}] drop {drop:+.4f}'
            say(lines, f"  {rep['name']:18s}" + cells)
    save_lines(OUT_FOLDER + '/simspace_' + SPLIT + '.txt', lines)
    print('saved', OUT_FOLDER + '/simspace_' + SPLIT + '.csv')


# 14. Cost
# On `n10000_seed0`, for each profile type: numbers per profile, bytes per profile as stored for search, build time per profile (building that one profile type from positions for the index and the queries, median of 3 runs) and exact query time (Yash's `run_queries`, 5 warm-up queries; D's time includes its 6 rotations). Saves `cost_<split>.csv` and `cost_<split>.txt`. Times depend on the machine.
# build one profile type only, as stored for search
def build_one(data, rows, rep, n_types):
    kind = rep['kind']
    if kind == 'C':
        c = tissue_counts(data, rows, parts=('C',))
        return c['C'].astype(np.uint8)
    if kind == 'S':
        c = tissue_counts(data, rows, parts=('S',))
        return c['S'].reshape(len(rows), -1).astype(np.uint8)
    f = rep['h_factor']
    c = tissue_counts(data, rows, parts=('slots',), h_factors=[f])
    if kind == 'Cbig':
        return np.ascontiguousarray(profile_cbig(c['slots'][f]))
    return np.ascontiguousarray(profile_rd(c['slots'][f], kind, rep['weighting']))

COST_COLUMNS = SUMMARY_COLUMNS + ['representation', 'kind', 'h_factor', 'weighting', 'features_per_profile',
                                  'bytes_per_profile', 'build_ms_per_profile', 'n_profiles_built']

# size and speed of every profile type, printed and saved
def cost():
    lines = []
    say(lines, f'Cost of each profile type, simulated tissue {COST_DATASET}, {SPLIT} queries')
    self_check(lines)
    reps = description_list()
    data = load_tissue(COST_DATASET)
    index_rows, query_rows = tissue_rows(data, load_split(DATA_FOLDER + '/' + COST_DATASET))
    rows = np.concatenate([index_rows, query_rows])
    n_idx = len(index_rows)
    n_types = int(data['cell_types'].max()) + 1
    ids = data['ids'][index_rows]
    q_ids = data['ids'][query_rows]

    # check: building each profile type alone gives the same arrays as building them all at once
    full = stored_profiles(tissue_counts(data, rows), n_types)
    same = True
    for rep in reps:
        one = build_one(data, rows, rep, n_types)
        if one.dtype != full[rep['name']].dtype or not np.array_equal(one, full[rep['name']]):
            say(lines, 'ERROR: the single build of ' + rep['name'] + ' differs from the full build')
            same = False
    if same:
        say(lines, 'check passed: building each profile type alone gives the same arrays as the full build '
                   'used in region_test()')

    out = []
    say(lines, f"\n  {'profile':18s} {'features':>9s} {'bytes':>8s} {'index MB':>10s} {'build us/prof':>14s} "
               f"{'query ms med':>13s} {'query p95':>11s}")
    for rep in reps:
        times = []
        for repeat in range(N_REPEATS):
            start = time.perf_counter()
            prof = build_one(data, rows, rep, n_types)
            times.append(time.perf_counter() - start)
        build_s = float(np.median(times))
        ip = prof[:n_idx]
        qp = prof[n_idx:]
        sums = ip.sum(axis=1, dtype=np.float64)

        def search(i, kind=rep['kind'], ip=ip, qp=qp, sums=sums):
            scores = scores_for(kind, qp[i], ip, sums, n_types)
            best = top10(scores, ids)
            return ids[best], scores[best], n_idx

        results = run_queries(search, q_ids)
        ms = np.array([r['time_ms'] for r in results])
        nf = n_features(rep['kind'], n_types)
        bpp = nf * prof.dtype.itemsize
        method = 'exact_weighted'
        if rep['kind'] == 'D':
            method = 'exact_weighted_best_turn'
        row = {}
        for c in SUMMARY_COLUMNS:
            row[c] = ''
        row.update({
            'data_source': 'simspace', 'dataset': COST_DATASET, 'split': SPLIT, 'n_index': n_idx,
            'n_features': nf, 'seed': 0, 'noise_pct': 0, 'method': method, 'config': rep['name'],
            'reference': '', 'k': TOP, 'n_queries': len(ms),
            'query_ms_median': float(np.median(ms)), 'query_ms_p95': float(np.percentile(ms, 95)),
            'candidate_fraction_mean': 1.0, 'build_s': build_s, 'index_bytes': int(ip.nbytes),
        })
        row['representation'] = rep['name']
        row['kind'] = rep['kind']
        row['h_factor'] = '' if rep['h_factor'] is None else rep['h_factor']
        row['weighting'] = rep['weighting'] or ''
        row['features_per_profile'] = nf
        row['bytes_per_profile'] = bpp
        row['build_ms_per_profile'] = 1000.0 * build_s / len(rows)
        row['n_profiles_built'] = len(rows)
        out.append(row)
        say(lines, f"  {rep['name']:18s} {nf:9d} {bpp:8d} {ip.nbytes / 1e6:10.2f} {1e6 * build_s / len(rows):14.1f} "
                   f"{np.median(ms):13.3f} {np.percentile(ms, 95):11.3f}")

    f = open(OUT_FOLDER + '/cost_' + SPLIT + '.csv', 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=COST_COLUMNS, restval='')
    writer.writeheader()
    for row in out:
        writer.writerow(row)
    f.close()

    c = out[0]
    worst = out[0]
    for row in out:
        if row['query_ms_median'] > worst['query_ms_median']:
            worst = row
    say(lines, f"\nSummary: C takes {c['bytes_per_profile']} bytes per profile and {c['query_ms_median']:.3f} ms per "
               f"exact query; the costliest profile type, {worst['representation']}, takes {worst['bytes_per_profile']} "
               f"bytes ({worst['bytes_per_profile'] / c['bytes_per_profile']:.0f} times C) and "
               f"{worst['query_ms_median']:.3f} ms per query ({worst['query_ms_median'] / c['query_ms_median']:.1f} "
               f"times C). Build times per profile are above (median of {N_REPEATS} runs over {len(rows)} profiles).")
    save_lines(OUT_FOLDER + '/cost_' + SPLIT + '.txt', lines)
    print('saved', OUT_FOLDER + '/cost_' + SPLIT + '.csv')


# 15. Fast search on the simulated tissue
# Rings with direction (`D h=d6 equal`) at 10,000 and 100,000 neighborhoods. One query: make its 6 rotations, ask FAISS for each rotation's nearest profiles, pool them, score the pool with the exact D score and keep the top 10 (Yash's `top10`).
#
# Settings: 1 = 8 clusters, 50 per rotation (the comparison step's FAISS setting); 2 = 16 clusters, 100 per rotation (the one in the report).
#
# For each dataset: the share of the exact top 10 that the fast search also finds (`recall_score` from Yash's `evaluate`), the size of the candidate set, the median query time of exact and fast search, the speed-up and region agreement for both. Saves `fast_search.csv` and `fast_search.txt` (`fast_search_setting1.*` for setting 1).
# D bin counts (n, 8, T) at h = d6, one sample at a time so the arrays stay small at 100K
def tissue_d_counts(data, rows):
    n_types = int(data['cell_types'].max()) + 1
    out = np.zeros((len(rows), N_SLOTS, n_types), dtype=np.int64)
    for smp in np.unique(data['samples'][rows]):
        own = np.flatnonzero(data['samples'] == smp)
        pos = np.flatnonzero(data['samples'][rows] == smp)
        xy = data['coords'][own]
        typ = data['cell_types'][own].astype(np.int64)
        tree = cKDTree(xy)
        center_xy = data['coords'][rows[pos]]
        dist, nb = tree.query(center_xy, k=7)
        local = np.searchsorted(own, rows[pos])
        if not np.array_equal(nb[:, 0], local):
            print('ERROR: the nearest cell of a center is not the center itself')
        d6 = dist[:, 6]
        lists = tree.query_ball_point(center_xy, r=RMAX_PER_H * 1.0 * d6 * (1.0 + 1e-9))
        lens = np.array([len(x) for x in lists])
        flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
        del lists
        cen = np.repeat(np.arange(len(pos)), lens)
        keep = flat != local[cen]
        flat = flat[keep]
        cen = cen[keep]
        rel = xy[flat] - center_xy[cen]
        slot = hex_slots(rel, 1.0 * d6[cen])
        out[pos] = count_by_slot(cen, slot, typ[flat], len(pos), n_types)
    return out, n_types

# D profiles of the index and the queries of one dataset
def build_tissue_d(name):
    data = load_tissue(name)
    index_rows, query_rows = tissue_rows(data, load_split(DATA_FOLDER + '/' + name))
    rows = np.concatenate([index_rows, query_rows])
    slots, n_types = tissue_d_counts(data, rows)
    prof = profile_rd(slots, 'D', 'equal')
    n_idx = len(index_rows)
    return {'index_prof': np.ascontiguousarray(prof[:n_idx]), 'query_prof': np.ascontiguousarray(prof[n_idx:]),
            'index_ids': data['ids'][index_rows], 'query_ids': data['ids'][query_rows],
            'index_regions': data['regions'][index_rows], 'query_regions': data['regions'][query_rows],
            'n_types': n_types}

# D profiles of the test neighborhoods of one seed, index and validation queries only
def build_control_d(seed):
    ctrl = repaint(build_seed(seed, SPACING), seed, N_TYPES)
    patches = np.flatnonzero((ctrl['split'] == 'index') | (ctrl['split'] == 'val'))
    counts = control_counts(ctrl, patches)
    prof = profile_rd(counts['slots'][1.0], 'D', 'equal')
    split = ctrl['split'][patches]
    ii = np.flatnonzero(split == 'index')
    qq = np.flatnonzero(split == 'val')
    return {'index_prof': np.ascontiguousarray(prof[ii]), 'query_prof': np.ascontiguousarray(prof[qq]),
            'index_ids': ctrl['ids'][patches][ii], 'query_ids': ctrl['ids'][patches][qq],
            'n_types': N_TYPES}

# exact and fast search functions for run_queries
def make_searches(d, built, n_cand):
    ip = d['index_prof']
    qp = d['query_prof']
    ids = d['index_ids']
    t = d['n_types']
    sums = ip.sum(axis=1, dtype=np.float64)

    def exact(i):
        scores = scores_for('D', qp[i], ip, sums, t)
        best = top10(scores, ids)
        return ids[best], scores[best], len(ids)

    def fast(i):
        cand = fast_candidates(built, qp[i], t, n_cand)
        scores = scores_for('D', qp[i], ip[cand], sums[cand], t)
        best = top10(scores, ids[cand])
        return ids[cand[best]], scores[best], len(cand)

    return exact, fast

# exact and fast search on one dataset, one summary row
def fast_dataset(name, setting):
    st = FAST_SETTINGS[setting]
    start = time.perf_counter()
    d = build_tissue_d(name)
    build_s = time.perf_counter() - start
    built = build_faiss(d['index_prof'], st['nprobe'])
    exact, fast = make_searches(d, built, st['n_cand'])
    reference = run_queries(exact, d['query_ids'])
    results = run_queries(fast, d['query_ids'])
    per_query = evaluate(reference, results)
    index = {'ids': d['index_ids'], 'regions': d['index_regions']}
    out = {'dataset': name, 'setting': setting, 'nprobe': st['nprobe'], 'per_turn': st['n_cand'],
           'n_index': len(d['index_ids']), 'n_queries': len(d['query_ids']), 'n_types': d['n_types'],
           'n_features': d['index_prof'].shape[1], 'build_s': build_s,
           'recall_score': float(np.mean([p['recall_score'] for p in per_query])),
           'shortlist_mean': float(np.mean([r['n_candidates'] for r in results])),
           'exact_ms': float(np.median([r['time_ms'] for r in reference])),
           'fast_ms': float(np.median([r['time_ms'] for r in results])),
           'region_exact': float(np.mean(region_agreement(reference, d['query_regions'], index))),
           'region_fast': float(np.mean(region_agreement(results, d['query_regions'], index))),
           'faiss_bytes': int(faiss_bytes(built))}
    out['speedup'] = out['exact_ms'] / out['fast_ms']
    return out

# with the whole index as candidate set, the fast search must give exactly the exact top 10
def fast_self_check(lines, tissue_name):
    problems = []
    checks = [('test neighborhoods', build_control_d(0), 40), (tissue_name, build_tissue_d(tissue_name), 30)]
    for label, d, n_queries in checks:
        n = len(d['index_ids'])
        built = build_faiss(d['index_prof'], 1)
        built['ivf'].nprobe = built['ivf'].nlist          # search every group
        exact, fast = make_searches(d, built, n)
        for i in range(n_queries):
            ids_e, scores_e, nc_e = exact(i)
            ids_f, scores_f, nc_f = fast(i)
            if nc_f != n or not np.array_equal(ids_e, ids_f) or not np.array_equal(scores_e, scores_f):
                problems.append(label + ': fast top 10 differs from exact for query ' + str(i))
    # the one-sample-at-a-time builder equals tissue_counts
    data = load_tissue(tissue_name)
    a, b = tissue_rows(data, load_split(DATA_FOLDER + '/' + tissue_name))
    rows = np.concatenate([a, b])
    lean, n_types = tissue_d_counts(data, rows)
    full = tissue_counts(data, rows, parts=('slots',), h_factors=[1.0])['slots'][1.0]
    if not np.array_equal(lean, full):
        problems.append('the one-sample builder differs from tissue_counts')
    for p in problems:
        say(lines, 'ERROR: ' + p)
    if len(problems) == 0:
        say(lines, 'self-check passed: with the whole index as candidate set the fast search gives exactly the exact '
                   'top 10 (40 test-neighborhood and 30 simulated-tissue queries); the one-sample builder equals '
                   'tissue_counts')

# fast search on every dataset, printed and saved
def fast_search(datasets=None, setting=2):
    if not HAVE_FAISS:
        print('faiss not installed, skipping the fast search')
        return
    if datasets is None:
        datasets = FAST_DATASETS
    tag = 'fast_search'
    if setting != 2:
        tag = 'fast_search_setting' + str(setting)
    st = FAST_SETTINGS[setting]
    lines = []
    say(lines, f"Fast search for Rings with direction: {st['nprobe']} clusters searched, {st['n_cand']} per rotation, "
               f"then the exact score")
    self_check(lines)
    fast_self_check(lines, datasets[0])
    rows = []
    say(lines, f"\n  {'dataset':16s} {'index':>8s} {'recall':>9s} {'candidates':>10s} {'exact ms':>10s} "
               f"{'fast ms':>9s} {'speed-up':>9s} {'region exact':>12s} {'region fast':>11s}")
    for name in datasets:
        r = fast_dataset(name, setting)
        rows.append(r)
        say(lines, f"  {name:16s} {r['n_index']:8d} {r['recall_score']:9.4f} {r['shortlist_mean']:10.1f} "
                   f"{r['exact_ms']:10.3f} {r['fast_ms']:9.3f} {r['speedup']:9.1f} {r['region_exact']:12.4f} "
                   f"{r['region_fast']:11.4f}")
        save_rows(OUT_FOLDER + '/' + tag + '.csv', rows)
    for size in sorted(set(r['n_index'] for r in rows)):
        g = [r for r in rows if r['n_index'] == size]
        say(lines, f"\n{size}-neighborhood index, mean of {len(g)} dataset(s): "
                   f"recall {np.mean([r['recall_score'] for r in g]):.4f}, "
                   f"candidates {np.mean([r['shortlist_mean'] for r in g]):.1f}, "
                   f"speed-up {np.mean([r['speedup'] for r in g]):.1f} times "
                   f"(exact {np.mean([r['exact_ms'] for r in g]):.2f} ms, fast {np.mean([r['fast_ms'] for r in g]):.2f} ms), "
                   f"region agreement exact {np.mean([r['region_exact'] for r in g]):.4f}, "
                   f"fast {np.mean([r['region_fast'] for r in g]):.4f}")
    save_lines(OUT_FOLDER + '/' + tag + '.txt', lines)
    print('saved', OUT_FOLDER + '/' + tag + '.csv')


# 16. Checks
# `self_check` runs first in every part: the bin lookup against a brute-force search, ring sizes 1/6/12, the ring-1 order and the 60-degree rotation, both weightings (with an empty ring), the D rotation similarity and ties in the layout agreement.
#
# `check` is the full check, run on its own:
# 1. The test neighborhoods of every seed: exactly k type-A cells among the 25 nearest and none outside, no ties in the 25 nearest or the layouts, the same counts for every layout, split sizes 120/40/40, and every type-A cell and every one of the 25 nearest inside the grid.
# 2. The profile types on the seed-0 neighborhoods: Shells' two shells add up to Counting, D's six ring-1 bins add up to R's ring 1 (worked out two separate ways), every profile sums to 1, and rotating a neighborhood by 60 degrees leaves D's best-rotation score unchanged.
# 3. If the simulated tissues are there: the spacing worked out again from them, and the same checks on `n10000_seed0` and `n10000_seed0_noise10`, where Counting from positions must equal `profiles.npy`.
#
# Saves `checks.txt`.
# print a line and keep it for the .txt file
def say(lines, text=''):
    print(text)
    lines.append(text)

# save printed lines as a text file
def save_lines(path, lines):
    f = open(path, 'w', encoding='utf-8', newline='\n')
    f.write('\n'.join(lines) + '\n')
    f.close()

# save a list of dicts as a csv, columns from the first row
def save_rows(path, rows):
    f = open(path, 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    f.close()

# quick checks on made-up cases
def self_check(lines):
    problems = []
    rng = np.random.default_rng(7)

    # 1. a point always falls in the bin whose middle is nearest to it (brute force over every bin)
    h = 1.7
    pts = rng.uniform(-6 * h, 6 * h, size=(4000, 2))
    q, r = hex_axial(pts, h)
    cand = np.array(hexes_up_to(8))
    mx, my = hex_middle(cand[:, 0], cand[:, 1], h)
    d = (pts[:, None, 0] - mx[None, :]) ** 2 + (pts[:, None, 1] - my[None, :]) ** 2
    best = cand[np.argmin(d, axis=1)]
    if not (np.array_equal(best[:, 0], q) and np.array_equal(best[:, 1], r)):
        problems.append('bin lookup differs from brute force')
    rings = [max(abs(a), abs(b), abs(a + b)) for a, b in hexes_up_to(2)]
    if np.bincount(rings).tolist() != [1, 6, 12]:
        problems.append('ring sizes are not 1, 6, 12')
    if hex_ring(np.array([[0.0, 0.0], [SQ3 * h, 0.0]]), h).tolist() != [0, 1]:
        problems.append('ring of the center or of the next bin is wrong')
    if abs(rings_max_radius(h) - h * np.hypot(2 * SQ3 + SQ3 / 2, 0.5)) > 1e-9:
        problems.append('rings_max_radius is wrong')

    # 2. ring-1 slots go counter-clockwise from +x, 60 degrees apart, and a 60-degree rotation moves each one on by one
    h = 1.3
    for k in range(6):
        mx, my = hex_middle(RING1_ORDER[k][0], RING1_ORDER[k][1], h)
        if abs(np.degrees(np.arctan2(my, mx)) % 360 - 60 * k) > 1e-9:
            problems.append('ring-1 order is wrong')
    pts = rng.uniform(-5 * h, 5 * h, size=(5000, 2))
    a = np.pi / 3
    turned = np.column_stack([np.cos(a) * pts[:, 0] - np.sin(a) * pts[:, 1],
                              np.sin(a) * pts[:, 0] + np.cos(a) * pts[:, 1]])
    s0 = hex_slots(pts, np.full(len(pts), h))
    s1 = hex_slots(turned, np.full(len(pts), h))
    ring1 = (s0 >= 1) & (s0 <= 6)
    if not np.array_equal(s1[ring1], (s0[ring1] % 6) + 1) or not np.array_equal(s1[~ring1], s0[~ring1]):
        problems.append('a 60-degree rotation does not move the ring-1 slots on by one')
    ring = hex_ring(pts, h)
    want = np.where(ring == 0, 0, np.where(ring == 1, 1, np.where(ring == 2, 7, -1)))
    if not np.array_equal(np.where(ring1, 1, s0), want):
        problems.append('slots and rings disagree')

    # 3. both weightings on a made-up grid with an empty ring 0 (T = 2)
    sc = np.zeros((1, N_SLOTS, 2), dtype=np.int64)
    sc[0, 1] = [2, 0]
    sc[0, 4] = [0, 2]
    sc[0, 7] = [3, 9]
    if not np.allclose(profile_rd(sc, 'R', 'total')[0], [0, 0, 2 / 16, 2 / 16, 3 / 16, 9 / 16]):
        problems.append('R total is wrong')
    if not np.allclose(profile_rd(sc, 'R', 'equal')[0], [0, 0, 0.25, 0.25, 0.125, 0.375]):   # 2 rings, half each
        problems.append('R equal is wrong')
    d_eq = profile_rd(sc, 'D', 'equal')[0]
    if abs(d_eq.sum() - 1) >= SUM_TOL or abs(d_eq[2] - 0.25) >= 1e-15 or abs(d_eq[9] - 0.25) >= 1e-15:
        problems.append('D equal is wrong')
    if not np.allclose(profile_cbig(sc)[0], [5 / 16, 11 / 16]):
        problems.append('C-big is wrong')

    # 4. a D profile and its rotated copy score 1, plain weighted Jaccard does not
    t = 3
    qc = rng.integers(0, 4, size=(1, N_SLOTS, t))
    qc[0, 1] += 5
    p = profile_rd(qc, 'D', 'total')[0]
    other = d_turns(p, t)[2][None, :]
    if abs(scores_for('D', p, other, None, t)[0] - 1.0) >= 1e-12 or weighted_jaccard_many(p, other)[0] >= 1.0:
        problems.append('D rotation similarity is wrong')

    # 5. ties in the layout agreement
    lay = np.array(['core', 'halves', 'mixed'] * 10)
    s = np.where(lay == 'core', 1.0, 0.5)
    s[lay == 'core'] -= np.arange(10) * 0.01
    if abs(arrangement_agreement(s, lay, 'core') - 1.0) >= 1e-12:
        problems.append('layout agreement without ties is wrong')
    if abs(arrangement_agreement(np.ones(30), lay, 'halves') - 1 / 3) >= 1e-12:
        problems.append('layout agreement with all tied is wrong')
    # 4 mixed above, then 6 core + 6 mixed tied for the last 6 slots: mixed expects 4 + 6 x 6/12 = 7
    s = np.zeros(30)
    mixed_rows = np.flatnonzero(lay == 'mixed')
    core_rows = np.flatnonzero(lay == 'core')
    s[mixed_rows[:4]] = 0.9
    s[mixed_rows[4:10]] = 0.7
    s[core_rows[:6]] = 0.7
    if abs(arrangement_agreement(s, lay, 'mixed') - 0.7) >= 1e-12 or abs(arrangement_agreement(s, lay, 'core') - 0.3) >= 1e-12:
        problems.append('layout agreement with a partial tie is wrong')

    for problem in problems:
        say(lines, 'ERROR: ' + problem)
    if len(problems) == 0:
        say(lines, 'quick self-check passed: bin lookup and rings, ring-1 order and 60-degree rotation, '
                   'both weightings (with an empty ring), D rotation similarity, agreement ties')
    return len(problems) == 0

# every check of one seed's test neighborhoods, a list of problems
def check_seed(ctrl, spacing):
    problems = []
    n = len(ctrl['ids'])
    if n != len(RECIPES) * len(LAYOUTS) * N_COPIES:
        problems.append('wrong number of neighborhoods: ' + str(n))
    for k_a in RECIPES:
        for layout in LAYOUTS:
            sel = (ctrl['recipe'] == k_a) & (ctrl['layout'] == layout)
            got = [int((ctrl['split'][sel] == s).sum()) for s in ['index', 'val', 'test']]
            if int(sel.sum()) != N_COPIES or got != [N_INDEX, N_VAL, N_TEST]:
                problems.append(f'split sizes {k_a} A {layout}: {got}')
    comps = {}
    for p in range(n):
        xy, types = patch_cells(ctrl, p)
        k_a = int(ctrl['recipe'][p])
        layout = str(ctrl['layout'][p])
        rows, dist = nearest_rows(xy, N_NEIGHBORS + 1)
        near = rows[:N_NEIGHBORS]
        if not np.all(xy[0] == 0.0):
            problems.append(f'neighborhood {p}: center cell not at (0, 0)')
        if types[0] != TYPE_OTHER:
            problems.append(f'neighborhood {p}: center cell is a type-A cell')
        if dist[rows[N_NEIGHBORS]] - dist[rows[N_NEIGHBORS - 1]] <= GAP_TOL:
            problems.append(f'neighborhood {p}: 25th and 26th nearest are tied')
        n_a_near = int((types[near] == TYPE_A).sum())
        n_a_all = int((types == TYPE_A).sum())
        if n_a_near != k_a:
            problems.append(f'neighborhood {p}: {n_a_near} type-A cells among the 25 nearest, want {k_a}')
        if n_a_all != n_a_near:
            problems.append(f'neighborhood {p}: {n_a_all - n_a_near} type-A cells outside the 25 nearest')
        # the type-A cells are exactly what the layout picks, with no tie
        near_xy = xy[near]
        is_a = types[near] == TYPE_A
        key = None
        if layout == 'core':
            key = dist[near]
        elif layout == 'halves':
            ang = ctrl['line_angle'][p]
            key = -(near_xy[:, 0] * np.cos(ang) + near_xy[:, 1] * np.sin(ang))
        if key is not None:
            srt = np.sort(key)
            want = key <= srt[k_a - 1]
            if not np.array_equal(want, is_a) or srt[k_a] - srt[k_a - 1] <= GAP_TOL:
                problems.append(f'neighborhood {p}: layout {layout} does not give its type-A cells cleanly')
        # every cell out to the furthest ring-2 corner at h = 1.5 x d6 is there
        need = rings_max_radius(max(H_FACTORS) * ctrl['d6'][p])
        if dist.max() < need:
            problems.append(f'neighborhood {p}: cells stop before the ring-2 edge')
        if ctrl['keep_radius'][p] < need + MARGIN * spacing - 1e-9:
            problems.append(f'neighborhood {p}: kept radius too small')
        if abs(np.sort(dist[1:])[5] - ctrl['d6'][p]) > 1e-12:
            problems.append(f'neighborhood {p}: stored d6 does not match')
        comp = tuple(np.bincount(types[near], minlength=N_TYPES))
        if k_a not in comps:
            comps[k_a] = set()
        comps[k_a].add(comp)
    for k_a in comps:
        if len(comps[k_a]) != 1:
            problems.append(f'{k_a} type-A cells: the 25-cell counts differ between neighborhoods')
    # every type-A cell and every one of the 25 nearest inside the grid, at both bin sizes
    for f in H_FACTORS:
        fail = 0
        for p in range(n):
            xy, types = patch_cells(ctrl, p)
            h = f * ctrl['d6'][p]
            ring = hex_ring(xy, h)
            near, dist = nearest_rows(xy)
            if (ring[types == TYPE_A] > MAX_RING).any() or (ring[near] > MAX_RING).any() \
                    or ctrl['keep_radius'][p] < rings_max_radius(h):
                fail += 1
        if fail:
            problems.append(f'{fail} neighborhoods have a cell they need outside the grid at h = {h_label(f)}')
    return problems

# median distance to the 6th nearest cell of a jittered grid with spacing 1, away from its edges
def unit_grid_d6():
    rng = np.random.default_rng(CALIB_SEED)
    g = np.arange(-60, 61)
    gx, gy = np.meshgrid(g, g)
    xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    xy += rng.uniform(-JITTER, JITTER, size=xy.shape)
    inner = np.abs(xy).max(axis=1) < 50
    tree = cKDTree(xy)
    d, _ = tree.query(xy[inner], k=7)
    return float(np.median(d[:, 6]))

# median d6 of every cell of the 10K clean tissues, each sample on its own
def tissue_d6():
    d6 = []
    for name in REGION_DATASETS:
        coords = np.load(DATA_FOLDER + '/' + name + '/coords.npy')
        samples = np.load(DATA_FOLDER + '/' + name + '/samples.npy')
        for s in np.unique(samples):
            d, _ = cKDTree(coords[samples == s]).query(coords[samples == s], k=7)
            d6.append(d[:, 6])
    return float(np.median(np.concatenate(d6)))

# S shells add up to C and D's ring-1 bins add up to R's ring 1, a list of problems
def check_counts(counts, c_reference, label):
    problems = []
    if not np.array_equal(counts['S'].sum(axis=1), c_reference):
        problems.append(label + ': S shells do not add up to C')
    if not np.all(counts['S'].sum(axis=(1, 2)) == N_NEIGHBORS):
        problems.append(label + ': S does not hold 25 cells')
    for f in H_FACTORS:
        sl = counts['slots'][f]
        rg = counts['rings'][f]
        if not np.array_equal(sl[:, 1:7].sum(axis=1), rg[:, 1]):
            problems.append(f'{label}: D ring-1 bins do not add up to R ring 1 at h = {h_label(f)}')
        if not (np.array_equal(sl[:, 0], rg[:, 0]) and np.array_equal(sl[:, 7], rg[:, 2])):
            problems.append(f'{label}: D rings 0 and 2 differ from R at h = {h_label(f)}')
    return problems

# largest gap between a profile's sum and 1
def sum_gap(prof):
    worst = 0.0
    for name in prof:
        worst = max(worst, float(np.abs(prof[name].sum(axis=1) - 1.0).max()))
    return worst

# the full check, printed and saved as checks.txt
def check():
    lines = []
    say(lines, 'Hexagonal ring profiles: full check')
    problems = []
    if not self_check(lines):
        problems.append('quick self-check')

    # 1. the test neighborhoods
    say(lines, '\nTest neighborhoods')
    have_tissue = all(os.path.exists(DATA_FOLDER + '/' + name + '/coords.npy') for name in REGION_DATASETS)
    if have_tissue:
        spacing = tissue_d6() / unit_grid_d6()
        say(lines, f'cell spacing worked out from the 10K clean tissues: a = {spacing:.4f} (the test uses {SPACING})')
    ctrls = {}
    for seed in CONTROL_SEEDS:
        ctrl = build_seed(seed, SPACING)
        ctrls[seed] = ctrl
        found = check_seed(ctrl, SPACING)
        n_cells = np.diff(ctrl['patch_start'])
        say(lines, f"seed {seed}: {len(ctrl['ids'])} neighborhoods, {len(ctrl['positions'])} cells "
                   f"(mean {n_cells.mean():.0f}, min {n_cells.min()}, max {n_cells.max()} per neighborhood); "
                   f"d6 {ctrl['d6'].min():.3f} to {ctrl['d6'].max():.3f}")
        for p in found[:10]:
            say(lines, '  ERROR: ' + p)
        if found:
            problems.append(f'seed {seed} neighborhoods')
        else:
            say(lines, '  checks passed: exactly k type-A cells among the 25 nearest and none outside, no ties, '
                       'the same counts for every layout, splits 120/40/40, every cell needed inside the grid')

    # 2. the profile types on the seed-0 neighborhoods (index and validation only)
    say(lines, '\nDescriptions, seed-0 neighborhoods')
    ctrl = ctrls[0]
    patches = np.flatnonzero(ctrl['split'] != 'test')
    counts = control_counts(ctrl, patches)
    prof = make_profiles(counts, N_TYPES)
    c_ref = np.zeros((len(patches), N_TYPES), dtype=np.int64)
    for i in range(len(patches)):
        xy, types = patch_cells(ctrl, patches[i])
        near, _ = nearest_rows(xy)
        c_ref[i] = np.bincount(types[near], minlength=N_TYPES)
    found = check_counts(counts, c_ref, 'seed 0')
    gap = sum_gap(prof)
    if gap > SUM_TOL:
        found.append(f'a profile does not sum to 1 (largest gap {gap:.1e})')
    for f in H_FACTORS:
        n_in = counts['slots'][f].sum(axis=(1, 2))
        empty0 = float((counts['slots'][f][:, 0].sum(axis=1) == 0).mean())
        say(lines, f'h = {h_label(f)}: cells in the grid mean {n_in.mean():.1f} (min {n_in.min()}, max {n_in.max()}); '
                   f'ring 0 empty in {100 * empty0:.1f}% of neighborhoods')
    # rotating each validation neighborhood by 60 degrees about its center must not change D's best-rotation score
    val = np.flatnonzero(ctrl['split'] == 'val')
    pos_of = {}
    for i in range(len(patches)):
        pos_of[patches[i]] = i
    val_pos = np.array([pos_of[p] for p in val])
    for f in H_FACTORS:
        turned = turned_control_slots(ctrl, val, np.radians(60), f)
        for wt in WEIGHTINGS:
            a = profile_rd(counts['slots'][f][val_pos], 'D', wt)
            b = profile_rd(turned, 'D', wt)
            change = []
            for i in range(len(val)):
                change.append(1.0 - scores_for('D', b[i], a[i:i + 1], None, N_TYPES)[0])
            say(lines, f'D h={h_label(f)} {wt}: a 60-degree rotation changes the best-rotation score by {np.mean(change):.2e} '
                       f'on average (only cells on a bin edge can move)')
            if np.mean(change) > 0.01:
                found.append(f'a 60-degree rotation changes D h={h_label(f)} {wt} by more than 0.01')
    for p in found:
        say(lines, '  ERROR: ' + p)
    if found:
        problems.append('profile types on the test neighborhoods')
    else:
        say(lines, f'  checks passed: S shells add up to C, D ring-1 bins add up to R ring 1 (two routes), '
                   f'every profile sums to 1 (largest gap {gap:.1e})')

    # 3. the simulated tissue
    say(lines, '\nSimulated tissue')
    if not have_tissue:
        say(lines, 'note: no simulated tissues in ' + DATA_FOLDER + ', skipped (run the tissues and splits steps)')
    for name in ['n10000_seed0', 'n10000_seed0_noise10']:
        if not os.path.exists(DATA_FOLDER + '/' + name + '/split.json'):
            continue
        data = load_tissue(name)
        index_rows, query_rows = tissue_rows(data, load_split(DATA_FOLDER + '/' + name))
        rows = np.concatenate([index_rows, query_rows])
        counts = tissue_counts(data, rows, parts=('C', 'S', 'slots', 'rings'))
        saved = np.rint(np.load(DATA_FOLDER + '/' + name + '/profiles.npy')[rows] * N_NEIGHBORS).astype(np.int64)
        found = check_counts(counts, saved, name)
        if not np.array_equal(counts['C'], saved):
            found.append(name + ': C from positions differs from profiles.npy')
        gap = sum_gap(make_profiles(counts, counts['n_types']))
        if gap > SUM_TOL:
            found.append(f'{name}: a profile does not sum to 1 (largest gap {gap:.1e})')
        for f in H_FACTORS:
            n_in = counts['slots'][f].sum(axis=(1, 2))
            edge = float((~interior_mask(data, rows, counts['d6'], f)).mean())
            say(lines, f'{name}, h = {h_label(f)}: cells in the grid mean {n_in.mean():.1f} (min {n_in.min()}, '
                       f'max {n_in.max()}); the grid reaches past the sample edge for {100 * edge:.1f}% of cells')
        for p in found:
            say(lines, '  ERROR: ' + p)
        if found:
            problems.append(name)
        else:
            say(lines, f'  checks passed ({len(index_rows)} index + {len(query_rows)} query cells): C from positions '
                       f'equals profiles.npy, S shells add up to it, D ring-1 bins add up to R ring 1, every '
                       f'profile sums to 1')

    if problems:
        say(lines, '\nERROR: checks failed: ' + ', '.join(problems))
    else:
        say(lines, '\nAll checks passed.')
    save_lines(OUT_FOLDER + '/checks.txt', lines)
    return len(problems) == 0


def run():
    # 17. Run everything
    # The arrangement test and its figure need no data. Region agreement and cost need the 10K tissues (clean and `_noise10`), the fast search also the 100K ones. Parts whose data is missing are skipped.
    arrangement_test()
    arrangement_test(wrong=10)
    arrangement_test(all_settings=True)
    if HAVE_FAISS:
        arrangement_test(fast=True)
    plot_arrangement_test()

    need = []
    for cond, noise, suffix in CONDITIONS:
        for name in REGION_DATASETS:
            need.append(name + suffix)
    missing = [name for name in need if not os.path.exists(DATA_FOLDER + '/' + name + '/split.json')]
    if missing:
        print('note: missing', ', '.join(missing), '- skipping region agreement and cost (run the tissues and splits steps)')
    else:
        region_test()
        cost()

    datasets = [name for name in FAST_DATASETS if os.path.exists(DATA_FOLDER + '/' + name + '/split.json')]
    if len(datasets) < len(FAST_DATASETS):
        print('note: running the fast search on', len(datasets), 'of', len(FAST_DATASETS), 'datasets')
    if datasets and HAVE_FAISS:
        fast_search(datasets)
