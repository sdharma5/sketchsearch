"""Shaker's part: where the fast methods lose region agreement.
run() recomputes every query and groups region agreement by region and by cell type."""

# How it works
# Run from the top folder of the repository:
#     python -m sketchsearch.region_by_group
#
# What it does:
#   1. Recomputes the top-10 results of every query, for every dataset, on the val
#      and test splits, for exact_weighted, exact_binary, wmh_scan (chosen),
#      binary_minhash (chosen) and lsh_rerank (chosen and team original). It uses
#      the same build and search functions as sketchsearch/costs.py and the settings in
#      results/synthetic/chosen_settings.json, without any timing. The recall_score_mean
#      of every run must equal results/synthetic/final/summary_<split>.csv within
#      1e-9, or the module stops. This only repeats a fixed computation; no setting
#      is chosen from it. Results go to results/synthetic/final/per_query/<dataset>_<split>.csv.
#   2. For every query: region agreement by 10 (share of the 10 result slots whose
#      result is in the query's region; an empty slot counts as 0).
#   3. Groups the queries by the query's region and by the query's center cell type
#      (cell_types.npy: the type of the cell at the middle of the neighborhood; in
#      the noisy datasets this is the type after label noise). The 3 seeds of a size
#      are pooled. For each group and method: number of queries, mean agreement, the
#      gap (exact method's agreement minus the method's agreement) and the chance level
#      (share of the index profiles that are in the query's region, mean over queries).
#      wmh_scan and lsh_rerank are compared with exact_weighted, binary_minhash with
#      exact_binary.
#   4. Weak spot test: on the clean data, a group is a
#      weak spot for a method at a size if it has at least 20 pooled queries on both
#      val and test, and the gap is at least 0.05 on both val and test.
#   5. The same tables for the noisy 10000 datasets (5, 10 and 20 percent), with no
#      weak spot test.
#
# Outputs, in results/synthetic/final/:
#   per_query/<dataset>_<split>.csv   team results format (save_results). The method
#                                     column is "<method>|<config>,<label>". time_ms is
#                                     0.0 because these runs are not timed.
#   region_by_group_<split>.csv       one row per size, noise, grouping, group and method
#   region_gap_by_type.png            test split, gap by center cell type, sizes 1000 and 100000
#
# The group tables are not per-dataset method summaries, so they cannot use
# SUMMARY_COLUMNS as a whole; they reuse its column names where the meaning is the same.

import csv
import json
import time

import numpy as np

from .shared_any import (DATA_FOLDER, N_NEIGHBORS, TOP, apply_split, evaluate, exact_scores_for,
                    list_datasets, load_dataset, load_results, load_split, save_results,
                    seed_and_noise, summarize)
from .costs import (CHOSEN_PATH, N_DATASETS, OUT_FOLDER, REFERENCE_OF, TEST_REFERENCE,
                     VAL_REFERENCE, build, make_search, region_agreement_by10, signature_file)

DATA_SOURCE = 'synthetic'
PER_QUERY_FOLDER = OUT_FOLDER + '/per_query'
FIGURE_PATH = OUT_FOLDER + '/region_gap_by_type.png'
SPLITS = ['val', 'test']
TOLERANCE = 1e-9
MIN_QUERIES = 20        # weak spot test: at least this many pooled queries on each split
MIN_GAP = 0.05          # weak spot test: gap at least this big on both splits
GAP_SLACK = 1e-12       # so a gap that is 0.05 on paper is not lost to rounding
CLEAN_SIZES = [1000, 10000, 100000]
NOISY_SIZE = 10000
NOISE_LEVELS = [5, 10, 20]
FIGURE_SIZES = [1000, 100000]
N_TYPES_SHOWN = 10

# the method "slots" of this study: (method, setting). A run labelled "both" fills
# the chosen slot, and for lsh_rerank also the team slot.
EXACT_SLOTS = [('exact_weighted', 'both'), ('exact_binary', 'both')]
FAST_SLOTS = [('wmh_scan', 'chosen'), ('binary_minhash', 'chosen'),
              ('lsh_rerank', 'chosen'), ('lsh_rerank', 'team')]
ALL_SLOTS = EXACT_SLOTS + FAST_SLOTS
SLOT_NAME = {('exact_weighted', 'both'): 'exact_weighted', ('exact_binary', 'both'): 'exact_binary',
             ('wmh_scan', 'chosen'): 'wmh_scan chosen', ('binary_minhash', 'chosen'): 'binary_minhash chosen',
             ('lsh_rerank', 'chosen'): 'lsh_rerank chosen', ('lsh_rerank', 'team'): 'lsh_rerank team'}
SHORT_NAME = {('wmh_scan', 'chosen'): 'wmh', ('binary_minhash', 'chosen'): 'bin_mh',
              ('lsh_rerank', 'chosen'): 'lsh_fz', ('lsh_rerank', 'team'): 'lsh_tm'}
GROUP_TABLE_COLUMNS = ['data_source', 'split', 'n_index', 'noise_pct', 'grouping', 'group',
                       'method', 'setting', 'config', 'reference', 'k', 'n_queries', 'n_datasets',
                       'region_agreement_by10_mean', 'reference_agreement_by10_mean', 'gap',
                       'chance_mean', 'weak_spot']


# 1. Small pieces

# one number per query: same-region results divided by 10; empty slots count as 0
def by10_per_query(results, query_regions, region_of):
    out = []
    for i in range(len(results)):
        same = 0
        for x in results[i]['result_ids']:
            if region_of[x] == int(query_regions[i]):
                same += 1
        out.append(same / TOP)
    return out


# share of the index profiles that are in each query's region
def chance_per_query(query_regions, index_regions):
    shares = np.bincount(index_regions, minlength=int(max(index_regions.max(), np.max(query_regions)) + 1))
    shares = shares / len(index_regions)
    return [float(shares[int(r)]) for r in query_regions]


# the runs to make for one dataset: list of (method, config without label, label)
def slot_runs(name, chosen):
    s = chosen['datasets'][name]
    runs = [('exact_weighted', 'block_size=16384', 'both'), ('exact_binary', 'bitset', 'both')]
    for method in ['wmh_scan', 'binary_minhash']:
        same = s['chosen'][method] == s['team_original'][method]
        runs.append((method, s['chosen'][method], 'both' if same else 'chosen'))
    f = s['chosen']['lsh_rerank']
    t = s['team_original']['lsh_rerank']
    if f == t:
        runs.append(('lsh_rerank', f, 'both'))
    else:
        runs.append(('lsh_rerank', f, 'chosen'))
        runs.append(('lsh_rerank', t, 'team'))
    return runs


# which study slots one run fills
def slots_of_run(method, label):
    if method in ['exact_weighted', 'exact_binary']:
        return [(method, 'both')]
    if label == 'both':
        if method == 'lsh_rerank':
            return [(method, 'chosen'), (method, 'team')]
        return [(method, 'chosen')]
    if label == 'chosen':
        return [(method, 'chosen')]
    return [(method, 'team')]


# the answer key a method is graded against
def reference_slot(slot):
    return (REFERENCE_OF[slot[0]], 'both')


# records: list of per-query dicts of one size, noise level and split (seeds pooled)
def group_rows(records, split, size, noise, weak_lookup=None):
    rows = []
    groupings = [('all', lambda r: 'all'), ('region', lambda r: r['region']),
                 ('cell_type', lambda r: r['cell_type'])]
    for grouping, key_of in groupings:
        groups = {}
        for r in records:
            groups.setdefault(key_of(r), []).append(r)
        for g in sorted(groups, key=lambda x: (str(type(x)), x)):
            members = groups[g]
            datasets = set(r['dataset'] for r in members)
            chance = float(np.mean([r['chance'] for r in members]))
            for slot in ALL_SLOTS:
                agree = float(np.mean([r['agree'][slot] for r in members]))
                ref = reference_slot(slot)
                ref_agree = float(np.mean([r['agree'][ref] for r in members]))
                is_fast = slot in FAST_SLOTS
                weak = ''
                if weak_lookup is not None and is_fast and grouping != 'all':
                    weak = 'yes' if weak_lookup.get((size, grouping, g, slot), False) else 'no'
                configs = sorted(set(r['config'][slot] for r in members))
                rows.append({'data_source': DATA_SOURCE, 'split': split, 'n_index': size,
                             'noise_pct': noise, 'grouping': grouping, 'group': g,
                             'method': slot[0], 'setting': slot[1], 'config': ';'.join(configs),
                             'reference': ref[0], 'k': TOP, 'n_queries': len(members),
                             'n_datasets': len(datasets), 'region_agreement_by10_mean': agree,
                             'reference_agreement_by10_mean': ref_agree,
                             'gap': (ref_agree - agree) if is_fast else '',
                             'chance_mean': chance, 'weak_spot': weak})
    return rows


# the weak spot test
def is_weak(val_row, test_row):
    if val_row is None or test_row is None:
        return False
    if val_row['n_queries'] < MIN_QUERIES or test_row['n_queries'] < MIN_QUERIES:
        return False
    return val_row['gap'] >= MIN_GAP - GAP_SLACK and test_row['gap'] >= MIN_GAP - GAP_SLACK


# 2. Self-check on made-up cases

# check region agreement and the weak spot test on small made-up cases
def toy_self_check():
    index = {'ids': np.array([1, 2, 3, 4]), 'regions': np.array([0, 0, 1, 1])}
    region_of = {1: 0, 2: 0, 3: 1, 4: 1}
    results = [{'result_ids': [1, 2, 3]}, {'result_ids': []}, {'result_ids': [3]}]
    regions = [0, 1, 1]
    per_q = by10_per_query(results, regions, region_of)
    assert per_q == [0.2, 0.0, 0.1], 'by-10 agreement per query is wrong'
    assert abs(sum(per_q) / 3 - region_agreement_by10(results, regions, index)) < 1e-15, \
        'per-query by-10 values do not average to costs.py number'
    assert chance_per_query([0, 1, 1], np.array([0, 0, 0, 1])) == [0.75, 0.25, 0.25], 'chance level is wrong'

    # two queries in group A, one in group B; the fast method loses one slot on query 1
    records = []
    for qid, reg, typ, ew, wmh in [(1, 0, 5, 0.9, 0.8), (2, 0, 5, 0.7, 0.7), (3, 1, 6, 0.5, 0.5)]:
        agree = {slot: 0.0 for slot in ALL_SLOTS}
        agree[('exact_weighted', 'both')] = ew
        agree[('wmh_scan', 'chosen')] = wmh
        records.append({'dataset': 'd', 'query_id': qid, 'region': reg, 'cell_type': typ,
                        'chance': 0.5, 'agree': agree, 'config': {s: 'c' for s in ALL_SLOTS}})
    rows = group_rows(records, 'val', 1, 0)
    pick = [r for r in rows if r['grouping'] == 'cell_type' and r['group'] == 5 and r['method'] == 'wmh_scan']
    assert len(pick) == 1 and pick[0]['n_queries'] == 2, 'grouping is wrong'
    assert abs(pick[0]['gap'] - 0.05) < 1e-12, 'gap is wrong'
    assert abs(pick[0]['region_agreement_by10_mean'] - 0.75) < 1e-12, 'group mean is wrong'

    # weak spot test
    def row(n, gap):
        return {'n_queries': n, 'gap': gap}
    assert is_weak(row(20, 0.05), row(25, 0.06)), 'test should accept 20 queries and gap 0.05'
    assert not is_weak(row(19, 0.2), row(25, 0.2)), 'test should need 20 queries on val'
    assert not is_weak(row(30, 0.2), row(30, 0.049)), 'test should need the gap on test too'
    assert not is_weak(row(30, 0.2), None), 'test should need both splits'

    assert slots_of_run('lsh_rerank', 'both') == [('lsh_rerank', 'chosen'), ('lsh_rerank', 'team')]
    assert slots_of_run('wmh_scan', 'both') == [('wmh_scan', 'chosen')]
    fake = {'datasets': {'d': {
        'chosen': {'wmh_scan': 'K=128,seed=42', 'binary_minhash': 'K=32,seed=42', 'lsh_rerank': 'K=32,b=8,r=4'},
        'team_original': {'wmh_scan': 'K=64,seed=42', 'binary_minhash': 'K=32,seed=42', 'lsh_rerank': 'K=64,b=8,r=8'}}}}
    assert [(m, lab) for m, c, lab in slot_runs('d', fake)] == [
        ('exact_weighted', 'both'), ('exact_binary', 'both'), ('wmh_scan', 'chosen'),
        ('binary_minhash', 'both'), ('lsh_rerank', 'chosen'), ('lsh_rerank', 'team')], 'run list is wrong'
    print('Self-check passed: by-10 agreement per query, chance level, grouping, gap, the weak spot '
          'test and the run list work on small made-up cases.')


# 3. Step 1: recompute the per-query results

# read a csv file into a list of rows
def read_csv_rows(path):
    f = open(path, 'r', newline='')
    rows = list(csv.DictReader(f))
    f.close()
    return rows


# recompute every method on one dataset and check it against the saved summary
def run_dataset(name, chosen, summaries, by10_saved, problems):
    data_dir = DATA_FOLDER + '/' + name
    data = load_dataset(data_dir)
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    cell_types = np.load(data_dir + '/cell_types.npy')
    if len(cell_types) != len(data['ids']):
        raise SystemExit('ERROR: cell_types.npy of ' + name + ' does not have one row per profile')
    index_profiles = index['counts'] / N_NEIGHBORS
    n_index = len(index['ids'])
    region_of = {}
    for row in range(n_index):
        region_of[int(index['ids'][row])] = int(index['regions'][row])

    runs = slot_runs(name, chosen)
    out = {split: {} for split in SPLITS}         # split -> run key -> results
    for method, config, label in runs:
        file_sigs = signature_file(data_dir, method, config)
        built, _, _ = build(method, config, index, index_profiles)
        if file_sigs is not None and not np.array_equal(built['sigs'], file_sigs[index['rows']]):
            raise SystemExit('ERROR: fresh ' + method + ' ' + config + ' signatures differ from '
                             'the saved file for ' + name)
        for split in SPLITS:
            queries = parts[split]
            search = make_search(method, config, built, index, queries, file_sigs)
            results = []
            for i in range(len(queries['ids'])):       # no timing: plain loop
                ids, scores, n_cand = search(i)
                results.append({'query_id': int(queries['ids'][i]),
                                'result_ids': [int(x) for x in ids],
                                'scores': [float(s) for s in scores],
                                'n_candidates': int(n_cand), 'time_ms': 0.0})
            out[split][(method, config, label)] = results
        built = None

    records = {}
    for split in SPLITS:
        queries = parts[split]
        ref_path = (VAL_REFERENCE + '/' + name + '_val.csv' if split == 'val'
                    else TEST_REFERENCE + '/' + name + '_test.csv')
        saved_refs = {k: load_results(ref_path, k) for k in ['exact_weighted', 'exact_binary']}
        for (method, config, label), res in out[split].items():
            # the recomputed exact runs must give the saved answer keys
            if method in saved_refs:
                for a, b in zip(res, saved_refs[method]):
                    if a['query_id'] != b['query_id'] or a['result_ids'] != b['result_ids'] or \
                            max([abs(x - y) for x, y in zip(a['scores'], b['scores'])] + [0.0]) > 1e-12:
                        problems.append(name + ' ' + split + ' ' + method + ' differs from ' + ref_path)
                        break
            # grade exactly as costs.py does
            ref = saved_refs[REFERENCE_OF[method]]
            if method in ['wmh_scan', 'binary_minhash']:
                kind = 'weighted' if method == 'wmh_scan' else 'binary'
                per_query = evaluate(ref, res, exact_scores_for(res, queries['counts'], index, kind))
            else:
                per_query = evaluate(ref, res)
            got = summarize(per_query, res, n_index)['recall_score_mean']
            full_config = config + ',' + label
            key = (name, method, full_config)
            if key not in summaries[split]:
                problems.append(str(key) + ' has no row in summary_' + split + '.csv')
            elif abs(float(got) - float(summaries[split][key]['recall_score_mean'])) > TOLERANCE:
                problems.append(str(key) + ' ' + split + ' recall_score_mean ' + repr(got) + ' vs saved ' +
                                summaries[split][key]['recall_score_mean'])
            # extra check: the dataset mean of the per-query by-10 values matches costs_<split>.csv
            per_q = by10_per_query(res, queries['regions'], region_of)
            if key in by10_saved[split] and abs(sum(per_q) / len(per_q) - float(by10_saved[split][key])) > TOLERANCE:
                problems.append(str(key) + ' ' + split + ' by-10 agreement differs from costs_' + split + '.csv')

        # per-query records for the group tables
        chance = chance_per_query(queries['regions'], index['regions'])
        q_types = cell_types[queries['rows']]
        recs = []
        for i in range(len(queries['ids'])):
            recs.append({'dataset': name, 'query_id': int(queries['ids'][i]),
                         'region': int(queries['regions'][i]), 'cell_type': int(q_types[i]),
                         'chance': chance[i], 'agree': {}, 'config': {}})
        for (method, config, label), res in out[split].items():
            per_q = by10_per_query(res, queries['regions'], region_of)
            for slot in slots_of_run(method, label):
                for i in range(len(recs)):
                    recs[i]['agree'][slot] = per_q[i]
                    recs[i]['config'][slot] = config
        records[split] = recs
    return out, records


# 4. Printing

# a number with 3 decimals
def fmt(x):
    return f"{x:6.3f}"


# table: split -> list of group rows. Prints one block per size/noise and grouping,
# val and test side by side as "val / test".
def print_tables(table, title_of, with_test):
    index = {}
    for split in SPLITS:
        for r in table[split]:
            index[(split, r['n_index'], r['noise_pct'], r['grouping'], r['group'], r['method'], r['setting'])] = r
    blocks = sorted(set((r['n_index'], r['noise_pct']) for r in table['val']))
    for size, noise in blocks:
        for grouping in ['region', 'cell_type']:
            groups = sorted(set(r['group'] for r in table['val'] if r['n_index'] == size and
                                r['noise_pct'] == noise and r['grouping'] == grouping))
            print()
            print(title_of(size, noise) + ', grouped by ' + ('query region' if grouping == 'region'
                                                             else 'center cell type') +
                  '. Each cell is "val / test". gap = exact agreement minus the method\'s.')
            head = f"{'group':>6s} {'queries':>9s} {'chance':>13s} {'exact_w':>13s} {'exact_b':>13s}"
            for slot in FAST_SLOTS:
                head += f" {'gap ' + SHORT_NAME[slot]:>15s}"
            print(head)
            for g in ['all'] + groups:
                gk = 'all' if g == 'all' else grouping
                cells = {}
                ok = True
                for split in SPLITS:
                    for slot in ALL_SLOTS:
                        r = index.get((split, size, noise, gk, g, slot[0], slot[1]))
                        if r is None:
                            ok = False
                        cells[(split, slot)] = r
                if not ok:
                    continue
                v = cells[('val', ALL_SLOTS[0])]
                t = cells[('test', ALL_SLOTS[0])]
                line = (f"{str(g):>6s} {str(v['n_queries']) + '/' + str(t['n_queries']):>9s} "
                        f"{fmt(v['chance_mean'])}/{fmt(t['chance_mean'])}")
                for slot in EXACT_SLOTS:
                    line += (f" {fmt(cells[('val', slot)]['region_agreement_by10_mean'])}/"
                             f"{fmt(cells[('test', slot)]['region_agreement_by10_mean'])}")
                for slot in FAST_SLOTS:
                    mark = ''
                    if with_test and cells[('val', slot)]['weak_spot'] == 'yes':
                        mark = '*'
                    line += f" {fmt(cells[('val', slot)]['gap'])}/{fmt(cells[('test', slot)]['gap'])}{mark:1s}"
                print(line)
    print()
    print('Columns: wmh = wmh_scan chosen, bin_mh = binary_minhash chosen (gap against exact_binary), '
          'lsh_fz = lsh_rerank chosen, lsh_tm = lsh_rerank team original.' +
          (' * = weak spot.' if with_test else ''))


# 5. Figure

# plot the region agreement gap by cell type
def draw_figure(test_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    # blue (method better than exact) - gray (no gap) - red (method worse than exact)
    cmap = LinearSegmentedColormap.from_list('gap', ['#2a78d6', '#f0efec', '#e34948'])
    grids = {}
    for size in FIGURE_SIZES:
        grid = np.full((N_TYPES_SHOWN, len(FAST_SLOTS)), np.nan)
        counts = np.zeros(N_TYPES_SHOWN, dtype=int)
        for r in test_rows:
            if r['n_index'] != size or r['noise_pct'] != 0 or r['grouping'] != 'cell_type':
                continue
            slot = (r['method'], r['setting'])
            if slot in FAST_SLOTS:
                grid[int(r['group']), FAST_SLOTS.index(slot)] = r['gap']
                counts[int(r['group'])] = r['n_queries']
        grids[size] = (grid, counts)
    biggest = max(float(np.nanmax(np.abs(g))) for g, _ in grids.values())
    limit = max(biggest, MIN_GAP)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    fig, axes = plt.subplots(1, len(FIGURE_SIZES), figsize=(11, 6.2), constrained_layout=True)
    for ax, size in zip(axes, FIGURE_SIZES):
        grid, counts = grids[size]
        image = ax.imshow(grid, cmap=cmap, norm=norm, aspect='auto')
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isnan(grid[i, j]):
                    ax.text(j, i, 'no queries', ha='center', va='center', fontsize=8, color='#6b6b68')
                    continue
                weight = 'bold' if grid[i, j] >= MIN_GAP - GAP_SLACK else 'normal'
                ax.text(j, i, f"{grid[i, j]:+.3f}", ha='center', va='center', fontsize=9,
                        color='#1a1a19', fontweight=weight)
        ax.set_xticks(range(len(FAST_SLOTS)))
        ax.set_xticklabels([SLOT_NAME[s].replace(' ', '\n') for s in FAST_SLOTS], fontsize=9)
        ax.set_yticks(range(N_TYPES_SHOWN))
        ax.set_yticklabels(['type' + str(t) + '  (n=' + str(counts[t]) + ')' for t in range(N_TYPES_SHOWN)],
                           fontsize=9)
        ax.set_title('n = ' + f"{size:,}" + ' (3 seeds pooled, test split)', fontsize=11)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('center cell type of the query')
    bar = fig.colorbar(image, ax=axes, shrink=0.8)
    bar.set_label('gap = exact agreement - method agreement\n(red: method finds fewer same-region results)')
    bar.outline.set_visible(False)
    fig.suptitle('Region agreement gap by center cell type (bold: gap of at least 0.05)', fontsize=12)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


# 6. Main

# region agreement of each method, by region and by cell type (both splits)
def run():
    main()


# recompute, check, group and save
def main():
    start_all = time.perf_counter()
    toy_self_check()

    f = open(CHOSEN_PATH, 'r')
    chosen = json.load(f)
    f.close()
    names = list_datasets(DATA_FOLDER)
    if len(names) != N_DATASETS:
        raise SystemExit('ERROR: expected ' + str(N_DATASETS) + ' datasets, found ' + str(len(names)))

    summaries = {}
    by10_saved = {}
    for split in SPLITS:
        summaries[split] = {(r['dataset'], r['method'], r['config']): r
                            for r in read_csv_rows(OUT_FOLDER + '/summary_' + split + '.csv')}
        by10_saved[split] = {(r['dataset'], r['method'], r['config']): r['region_agreement_by10']
                             for r in read_csv_rows(OUT_FOLDER + '/costs_' + split + '.csv')}

    # step 1: recompute everything, check, and only then write
    all_out = {}
    all_records = {split: [] for split in SPLITS}
    problems = []
    n_checked = 0
    for name in names:
        start = time.perf_counter()
        out, records = run_dataset(name, chosen, summaries, by10_saved, problems)
        all_out[name] = out
        for split in SPLITS:
            all_records[split].extend(records[split])
            n_checked += len(out[split])
        print(f"  {name:22s} {len(out['val'])} runs x 2 splits in {time.perf_counter() - start:6.1f} s")
        if problems:
            break
    if problems:
        print('CHECK FAILED:')
        for p in problems[:20]:
            print('  ', p)
        raise SystemExit('Stopping: the recomputed results do not match the saved summaries. Nothing was written.')
    print('Check passed: all', n_checked, 'recomputed runs give the recall_score_mean in summary_<split>.csv '
          'within', TOLERANCE, '; the exact runs give the saved answer keys, and the by-10 agreement matches '
          'costs_<split>.csv.')

    for name in names:
        for split in SPLITS:
            save_results(PER_QUERY_FOLDER + '/' + name + '_' + split + '.csv',
                         {m + '|' + c + ',' + lab: res for (m, c, lab), res in all_out[name][split].items()})

    # steps 2 to 5: group tables
    def size_noise(rec):
        seed, noise = seed_and_noise(rec['dataset'])
        return int(rec['dataset'].split('_')[0][1:]), int(noise)

    blocks = [(s, 0) for s in CLEAN_SIZES] + [(NOISY_SIZE, p) for p in NOISE_LEVELS]
    table = {split: [] for split in SPLITS}
    for split in SPLITS:
        for size, noise in blocks:
            recs = [r for r in all_records[split] if size_noise(r) == (size, noise)]
            table[split].extend(group_rows(recs, split, size, noise))

    # weak spot test, clean data only
    lookup = {split: {(r['n_index'], r['grouping'], r['group'], (r['method'], r['setting'])): r
                      for r in table[split] if r['noise_pct'] == 0} for split in SPLITS}
    weak = {}
    for key, v in lookup['val'].items():
        if key[3] in FAST_SLOTS and key[1] != 'all':
            weak[key] = is_weak(v, lookup['test'].get(key))
    for split in SPLITS:
        for r in table[split]:
            key = (r['n_index'], r['grouping'], r['group'], (r['method'], r['setting']))
            if r['noise_pct'] == 0 and key in weak:
                r['weak_spot'] = 'yes' if weak[key] else 'no'

    for split in SPLITS:
        path = OUT_FOLDER + '/region_by_group_' + split + '.csv'
        f = open(path, 'w', newline='')
        writer = csv.DictWriter(f, fieldnames=GROUP_TABLE_COLUMNS)
        writer.writeheader()
        for r in table[split]:
            writer.writerow(r)
        f.close()
    draw_figure(table['test'])

    # step 7: print
    clean = {split: [r for r in table[split] if r['noise_pct'] == 0] for split in SPLITS}
    noisy = {split: [r for r in table[split] if r['noise_pct'] != 0] for split in SPLITS}
    print()
    print('===== Clean data (3 seeds pooled per size) =====')
    print_tables(clean, lambda s, p: f"n = {s:,}", True)
    print()
    print('===== Noisy 10000 datasets (3 seeds pooled per noise level; no weak spot test) =====')
    print('Cell type here is the label after noise, as saved in that dataset\'s cell_types.npy.')
    print_tables(noisy, lambda s, p: f"n = {s:,}, {p}% noise", False)

    print()
    print('Weak spots (clean data; at least', MIN_QUERIES, 'pooled queries and gap >=', MIN_GAP,
          'on both val and test):')
    found = [k for k in weak if weak[k]]
    found.sort(key=lambda k: (k[0], ALL_SLOTS.index(k[3]), k[1], k[2]))
    if not found:
        print('  None. No group lost 0.05 or more region agreement on both splits; everything else is noise.')
    for k in found:
        v = lookup['val'][k]
        t = lookup['test'][k]
        what = 'region ' + str(k[2]) if k[1] == 'region' else 'center cell type ' + str(k[2])
        print(f"  - {SLOT_NAME[k[3]]} at n = {k[0]:,}, {what}: gap {v['gap']:.3f} on val "
              f"({v['n_queries']} queries) and {t['gap']:.3f} on test ({t['n_queries']} queries) "
              f"against {v['reference']}.")

    minutes = (time.perf_counter() - start_all) / 60
    print()
    print('Summary: recomputed', n_checked, 'runs on', len(names), 'datasets (val and test) in',
          round(minutes, 1), 'minutes; they match the saved summaries. Grouped the queries by region and by '
          'center cell type, found', len(found), 'weak spot(s) on the clean data.')
    print('Saved', PER_QUERY_FOLDER + '/<dataset>_<split>.csv')
    for split in SPLITS:
        print('Saved', OUT_FOLDER + '/region_by_group_' + split + '.csv')
    print('Saved', FIGURE_PATH)


if __name__ == '__main__':
    main()
