"""Shaker's part: the LSH setting for each dataset size.
run() tries 9 settings on the 9 clean datasets (validation split) and picks one per size."""

# How it works
# For the 9 clean datasets (n1000, n10000, n100000, seeds 0 to 2), validation
# split only, try K in [32, 64, 128] and r in [4, 8, 16] with b = K / r.
# Build and search the same way as run_lsh_on in Sai's original notebook section 13,
# using the saved signatures_K*.npy files. The answer key is read from
# results/synthetic/exact/reference/<dataset>_val.csv.
#
# Self-check first: the K=64, b=8, r=8 rows must match
# results/synthetic/lsh/summary_val.csv. Then a simple criterion picks a setting for
# each size.
#
# Run:  python -m sketchsearch.banding
#       python -m sketchsearch.banding --time n100000_seed0 64 8    (time one setting only)

import csv
import json
import os
import sys
import time

import numpy as np

from .shared_any import (DATA_FOLDER, PROJECT, TOP, apply_split, check_results,
                    evaluate, exact_weighted_search, load_dataset, load_results,
                    load_split, peak_memory, region_agreement, run_queries,
                    seed_and_noise, summarize, write_summary)
from .lsh_any import build_index, index_size, lsh_search

SPLIT = 'val'                 # never 'test' in this module
DATA_SOURCE = 'synthetic'
RESULTS = PROJECT + '/results/' + DATA_SOURCE
OUT_FOLDER = RESULTS + '/banding'

SIZES = ['n1000', 'n10000', 'n100000']
SEEDS = ['0', '1', '2']
DATASETS = [size + '_seed' + seed for size in SIZES for seed in SEEDS]

K_VALUES = [32, 64, 128]
R_VALUES = [4, 8, 16]
SETTINGS = [(K, K // r, r) for K in K_VALUES for r in R_VALUES]   # (K, b, r)
CURRENT = (64, 8, 8)

PASS_RECALL = 0.90
CHECK_COLUMNS = ['recall_id_mean', 'recall_score_mean', 'score_loss_mean',
                 'candidate_fraction_mean']
TOLERANCE = 1e-9

RULE_TEXT = (
    'For each size, average over the 3 seeds. '
    'A setting passes if mean recall_score >= 0.90. Keep K=64, b=8, r=8 for that size, '
    'unless (a) it does not pass, or (b) another passing setting has mean '
    'candidate_fraction at most half of 8x8\'s. In those cases pick the passing setting '
    'with the smallest mean candidate_fraction (ties: smaller K). If nothing passes, '
    'pick the setting with the highest mean recall_score and say so clearly.'
)


# the config text of one LSH setting, like K=64,b=8,r=8
def config_text(K, b, r):
    return 'K=' + str(K) + ',b=' + str(b) + ',r=' + str(r)


# a short name for plots, like 8 x 8 (64)
def short_name(K, b, r):
    return str(b) + ' x ' + str(r) + ' (' + str(K) + ')'


# everything a dataset needs, loaded once and shared by its settings
def load_one(name):
    data_dir = DATA_FOLDER + '/' + name
    d = load_dataset(data_dir)
    p = apply_split(d, load_split(data_dir))
    idx = p['index']
    qs = p[SPLIT]
    sums = idx['counts'].sum(axis=1, dtype=np.float64)
    ref = load_results(RESULTS + '/exact/reference/' + name + '_' + SPLIT + '.csv', 'exact_weighted')
    # the answer key must be for exactly these queries, in this order
    ref_ids = [r['query_id'] for r in ref]
    if ref_ids != [int(x) for x in qs['ids']]:
        raise SystemExit('ERROR: answer key queries do not match the ' + SPLIT + ' queries of ' + name)
    return {'name': name, 'data_dir': data_dir, 'idx': idx, 'qs': qs, 'sums': sums, 'ref': ref,
            'sigs': {}}


# Python lists of signatures for the index and query rows, the same as
# get_fingerprints + pick_sigs in sai.ipynb (np.load(...).tolist())
def signatures_for(ds, K):
    if K not in ds['sigs']:
        all_sigs = np.load(ds['data_dir'] + '/signatures_K' + str(K) + '.npy').tolist()
        i_sigs = [all_sigs[row] for row in ds['idx']['rows']]
        q_sigs = [all_sigs[row] for row in ds['qs']['rows']]
        ds['sigs'] = {K: (i_sigs, q_sigs)}      # keep only one K at a time to save memory
    return ds['sigs'][K]


# the same steps as run_lsh_on in sai.ipynb section 13, minus the exact
# search (the answer key is loaded from file) and minus saving per-query files
def run_setting(ds, K, b, r):
    name = ds['name']
    idx = ds['idx']
    qs = ds['qs']
    sums = ds['sums']
    n_idx = len(idx['ids'])
    i_sigs, q_sigs = signatures_for(ds, K)

    start = time.perf_counter()
    buckets_list = build_index(i_sigs, b, r)
    build_s = time.perf_counter() - start

    def search(i):
        return lsh_search(buckets_list, q_sigs[i], qs['counts'][i], b, r, idx, sums)

    res = run_queries(search, qs['ids'])
    check_results(res)

    agree = None
    if idx['regions'] is not None:
        agree = region_agreement(res, qs['regions'], idx)
    seed, noise = seed_and_noise(name)
    row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': SPLIT,
           'n_index': n_idx, 'n_features': idx['counts'].shape[1], 'seed': seed, 'noise_pct': noise, 'k': TOP,
           'method': 'lsh_rerank', 'config': config_text(K, b, r),
           'reference': 'exact_weighted', 'build_s': build_s,
           'index_bytes': index_size(buckets_list, r, idx, sums),
           'peak_query_bytes': peak_memory(search, min(20, len(qs['ids'])))}
    row.update(summarize(evaluate(ds['ref'], res), res, n_idx, agree))
    return row


# the K=64, b=8, r=8 rows must match Sai's saved summary
def self_check(rows_8x8):
    path = RESULTS + '/lsh/summary_' + SPLIT + '.csv'
    f = open(path, 'r', newline='')
    saved = {}
    for row in csv.DictReader(f):
        if row['method'] == 'lsh_rerank' and row['config'] == config_text(*CURRENT):
            saved[row['dataset']] = row
    f.close()

    problems = []
    for row in rows_8x8:
        name = row['dataset']
        if name not in saved:
            problems.append(name + ': no lsh_rerank row in ' + path)
            continue
        for col in CHECK_COLUMNS:
            diff = abs(float(row[col]) - float(saved[name][col]))
            if diff > TOLERANCE:
                problems.append(name + ' ' + col + ': got ' + repr(row[col]) +
                                ', saved ' + saved[name][col])
    if problems:
        print('SELF-CHECK FAILED:')
        for p in problems:
            print('  ', p)
        raise SystemExit('Stopping: K=64, b=8, r=8 does not reproduce ' + path)
    print('Self-check passed: K=64, b=8, r=8 matches', path, 'on all', len(rows_8x8),
          'datasets (', ', '.join(CHECK_COLUMNS), ', within', TOLERANCE, ')')


# mean recall_score and candidate fraction over the 3 seeds, per size and setting
def size_means(rows):
    means = {}
    for size in SIZES:
        means[size] = {}
        for K, b, r in SETTINGS:
            picked = [row for row in rows
                      if row['dataset'].split('_')[0] == size and row['config'] == config_text(K, b, r)]
            if len(picked) != len(SEEDS):
                raise SystemExit('ERROR: expected ' + str(len(SEEDS)) + ' rows for ' + size +
                                 ' ' + config_text(K, b, r) + ', found ' + str(len(picked)))
            means[size][(K, b, r)] = {
                'recall_score': sum(float(x['recall_score_mean']) for x in picked) / len(picked),
                'candidate_fraction': sum(float(x['candidate_fraction_mean']) for x in picked) / len(picked),
            }
    return means


# the criterion, for one size; m maps (K, b, r) to its means
def choose(m):
    passing = [s for s in SETTINGS if m[s]['recall_score'] >= PASS_RECALL]
    base = m[CURRENT]
    if not passing:
        best = sorted(SETTINGS, key=lambda s: (-m[s]['recall_score'], m[s]['candidate_fraction'], s[0]))[0]
        return best, 'nothing passes'
    cheapest = sorted(passing, key=lambda s: (m[s]['candidate_fraction'], s[0]))[0]
    if CURRENT not in passing:
        return cheapest, '8x8 does not pass'
    much_cheaper = [s for s in passing
                    if s != CURRENT and m[s]['candidate_fraction'] <= 0.5 * base['candidate_fraction']]
    if much_cheaper:
        return cheapest, 'another passing setting checks at most half as many candidates'
    return CURRENT, 'keep'


# plot recall against candidates checked, one panel per size
def make_figure(means, choices, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {32: '#2a78d6', 64: '#eb6834', 128: '#1baf7a'}    # one color per K
    markers = {32: 'o', 64: 's', 128: '^'}                       # and one shape, so color is not alone
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, size in zip(axes, SIZES):
        m = means[size]
        for K in K_VALUES:
            xs = [m[s]['candidate_fraction'] for s in SETTINGS if s[0] == K]
            ys = [m[s]['recall_score'] for s in SETTINGS if s[0] == K]
            ax.scatter(xs, ys, s=50, color=colors[K], marker=markers[K], label='K = ' + str(K),
                       edgecolors='white', linewidths=1, zorder=3)
        # labels: start each one just right of its point, and move it down a
        # line at a time until it does not overlap a label already placed
        ax.set_xscale('log')
        ax.autoscale_view()
        to_points = 72.0 / fig.dpi
        placed = []     # (left, right, y) of each label, in points
        for s in sorted(SETTINGS, key=lambda s: -m[s]['recall_score']):
            x = m[s]['candidate_fraction']
            y = m[s]['recall_score']
            px, py = ax.transData.transform((x, y)) * to_points
            text = short_name(*s)
            left = px + 6
            right = left + len(text) * 4.8
            dy = 4
            while any(left < b[1] and b[0] < right and abs(py + dy - b[2]) < 10 for b in placed):
                dy -= 10
            placed.append((left, right, py + dy))
            ax.annotate(text, (x, y), textcoords='offset points', xytext=(6, dy), fontsize=8,
                        color='#444444')
        # ring around the current 8x8 setting
        c = m[CURRENT]
        ax.scatter([c['candidate_fraction']], [c['recall_score']], s=260, facecolors='none',
                   edgecolors='black', linewidths=1.5, zorder=4, label='current 8 x 8 (64)')
        # star on the chosen setting, if it is not 8x8
        chosen = choices[size][0]
        if chosen != CURRENT:
            ch = m[chosen]
            ax.scatter([ch['candidate_fraction']], [ch['recall_score']], s=260, marker='*',
                       facecolors='none', edgecolors='#b00020', linewidths=1.5, zorder=4,
                       label='chosen')
        ax.axhline(PASS_RECALL, color='#888888', linestyle='--', linewidth=1, zorder=1)
        ax.set_xscale('log')
        ax.set_title(size + ' (mean of 3 seeds, validation)')
        ax.set_xlabel('mean candidate fraction (log scale)')
        ax.grid(True, color='#e6e6e6', linewidth=0.6, zorder=0)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('mean recall_score')
    axes[0].legend(loc='lower right', fontsize=8, frameon=False)
    fig.suptitle('LSH banding: recall_score vs share of index checked (dashed line = 0.90 pass mark)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# time one LSH setting on one dataset, write nothing
def time_one(name, K, r):
    b = K // r
    start = time.perf_counter()
    ds = load_one(name)
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    signatures_for(ds, K)
    sig_s = time.perf_counter() - start
    start = time.perf_counter()
    row = run_setting(ds, K, b, r)
    run_s = time.perf_counter() - start
    print(name, config_text(K, b, r), ': load', round(load_s, 1), 's, signatures', round(sig_s, 1),
          's, build+search', round(run_s, 1), 's (build', round(row['build_s'], 1), 's), candidate fraction',
          round(row['candidate_fraction_mean'], 4), ', recall_score', round(row['recall_score_mean'], 4))


# try every LSH setting and pick one per size (validation split)
def run():
    main([])


# try every setting on every clean dataset, check, pick and save
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 4 and argv[0] == '--time':
        time_one(argv[1], int(argv[2]), int(argv[3]))
        return
    if SPLIT != 'val':
        raise SystemExit('This module only uses the validation split.')
    os.makedirs(OUT_FOLDER, exist_ok=True)
    total_start = time.perf_counter()

    # step 1: K=64, b=8, r=8 on every dataset, and the self-check
    print('Step 1: K=64, b=8, r=8 on the 9 clean datasets')
    rows = []
    for name in DATASETS:
        ds = load_one(name)
        row = run_setting(ds, *CURRENT)
        rows.append(row)
        print(f"  {name:15s} recall_score={row['recall_score_mean']:.4f}  "
              f"candidates={row['candidate_fraction_mean']:.4f}")
    self_check(rows)

    # step 2: the other 8 settings
    print('Step 2: the other settings')
    for name in DATASETS:
        start = time.perf_counter()
        ds = load_one(name)
        for K, b, r in SETTINGS:
            if (K, b, r) == CURRENT:
                continue
            row = run_setting(ds, K, b, r)
            rows.append(row)
            print(f"  {name:15s} {config_text(K, b, r):14s} recall_score={row['recall_score_mean']:.4f}  "
                  f"candidates={row['candidate_fraction_mean']:.4f}")
        ds = None
        print('  ', name, 'done in', round(time.perf_counter() - start, 1), 's')

    # same order as the settings list, for an easy-to-read file
    order = {config_text(*s): i for i, s in enumerate(SETTINGS)}
    rows.sort(key=lambda x: (DATASETS.index(x['dataset']), order[x['config']]))
    csv_path = OUT_FOLDER + '/banding_' + SPLIT + '.csv'
    write_summary(csv_path, rows)

    # step 3: apply the criterion
    means = size_means(rows)
    choices = {size: choose(means[size]) for size in SIZES}

    out = {'split': SPLIT, 'datasets': DATASETS, 'pass_recall_score': PASS_RECALL,
           'criterion': RULE_TEXT, 'by_size': {}}
    for size in SIZES:
        chosen, reason = choices[size]
        out['by_size'][size] = {
            'chosen': config_text(*chosen),
            'reason': reason,
            'nothing_passes': reason == 'nothing passes',
            'means': {config_text(*s): means[size][s] for s in SETTINGS},
        }
    json_path = OUT_FOLDER + '/chosen_banding.json'
    f = open(json_path, 'w')
    json.dump(out, f, indent=1)
    f.close()

    png_path = OUT_FOLDER + '/banding_' + SPLIT + '.png'
    make_figure(means, choices, png_path)

    # summary in plain English
    print()
    print('Saved', csv_path)
    print('Saved', json_path)
    print('Saved', png_path)
    print('Total time:', round((time.perf_counter() - total_start) / 60, 1), 'minutes')
    print()
    print(f"{'size':8s} | {'8x8 recall':>10s} {'8x8 cand':>9s} | {'chosen':22s} {'recall':>7s} {'cand':>7s}")
    for size in SIZES:
        base = means[size][CURRENT]
        chosen, reason = choices[size]
        ch = means[size][chosen]
        print(f"{size:8s} | {base['recall_score']:10.3f} {base['candidate_fraction']:9.4f} | "
              f"{config_text(*chosen):22s} {ch['recall_score']:7.3f} {ch['candidate_fraction']:7.4f}")
    print()
    for size in SIZES:
        base = means[size][CURRENT]
        chosen, reason = choices[size]
        ch = means[size][chosen]
        if reason == 'keep':
            print(f"{size}: keep 8x8 (recall_score {base['recall_score']:.3f} passes, and no passing "
                  f"setting checks half as many candidates or fewer).")
        elif reason == 'nothing passes':
            print(f"{size}: NOTHING PASSES 0.90. Change to {short_name(*chosen)} because it has the highest "
                  f"mean recall_score ({ch['recall_score']:.3f}); 8x8 gets {base['recall_score']:.3f}.")
        elif reason == '8x8 does not pass':
            print(f"{size}: change to {short_name(*chosen)} because 8x8 only reaches recall_score "
                  f"{base['recall_score']:.3f}, and this is the cheapest passing setting "
                  f"({ch['recall_score']:.3f} recall, {ch['candidate_fraction']:.4f} of the index checked).")
        else:
            print(f"{size}: change to {short_name(*chosen)} because it still passes ({ch['recall_score']:.3f}) "
                  f"while checking {ch['candidate_fraction']:.4f} of the index, at most half of 8x8's "
                  f"{base['candidate_fraction']:.4f}.")


if __name__ == '__main__':
    main()
