"""Shaker's part: the test results by size.
run() prints them next to the validation results and checks them against the minhash step."""

# How it works
# This module only reads result files. It changes no setting and no existing
# result file. The one file it writes is results/synthetic/final/test_outcomes.csv.
#
# Run from the top folder of the repository:
#     python -m sketchsearch.test_report
#
# What it prints:
#   1. Consistency check: wmh_scan and binary_minhash with the team settings in
#      results/synthetic/final/summary_test.csv against the team's own test run in
#      results/synthetic/minhash/summary_test.csv (PASS or FAIL).
#   2. Outcomes for the clean datasets, using the test thresholds in
#      results/synthetic/chosen_settings.json, with the validation mean next to it.
#   3. The same table for the noisy datasets, without outcomes.
#   4. Costs on test for the 100000 size.
#   5. The comparison notebook's test results for the 100000 size.
#   6. One sentence per size.

import csv
import json
import os
import sys

from . import config
PROJECT = os.path.abspath(config.FOLDER)    # set in config.py
RESULTS = PROJECT + '/results/synthetic'
FINAL = RESULTS + '/final'
SUMMARY_TEST = FINAL + '/summary_test.csv'
SUMMARY_VAL = FINAL + '/summary_val.csv'
COSTS_TEST = FINAL + '/costs_test.csv'
TEAM_TEST = RESULTS + '/minhash/summary_test.csv'   # the minhash step of run_all.py, --split test
CHOSEN_PATH = RESULTS + '/chosen_settings.json'
COMPARISON_TABLE = RESULTS + '/comparison/comparison_table_test.csv'
OUTCOMES_OUT = FINAL + '/test_outcomes.csv'

SIZES = ['n1000', 'n10000', 'n100000']
NOISY_SIZES = ['n1000', 'n10000']
NOISES = [5, 10, 20]
SEEDS = [0, 1, 2]
TUNED = ['wmh_scan', 'binary_minhash', 'lsh_rerank']
ALL_METHODS = ['exact_weighted', 'exact_binary'] + TUNED
TEAM_SCAN = {'wmh_scan': 'K=64,seed=42', 'binary_minhash': 'K=32,seed=42'}
CHECK_COLUMNS = ['recall_id_mean', 'recall_score_mean', 'score_loss_mean',
                 'region_agreement_mean']
TOLERANCE = 1e-9
ROLE_ORDER = {'chosen': 0, 'both': 1, 'team': 2}

OUTCOME_COLUMNS = ['size', 'method', 'role', 'config',
                   'test_mean_recall_score', 'test_lowest_seed_recall_score',
                   'test_seed0', 'test_seed1', 'test_seed2', 'outcome',
                   'val_mean_recall_score', 'val_lowest_seed_recall_score',
                   'test_minus_val']


# 1. Small helpers

# read a csv file into a list of rows
def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


# 'K=64,seed=42,both' -> ('K=64,seed=42', 'both'). Team files have no label.
def split_label(config):
    parts = config.split(',')
    if parts[-1] in ROLE_ORDER:
        return ','.join(parts[:-1]), parts[-1]
    return config, ''


# the size part of a dataset name, like n10000
def size_of(dataset):
    return dataset.split('_')[0]


# The test thresholds, word for word: holds if >= 0.90, near if between
# 0.85 and 0.90, fails if below 0.85.
def outcome_for(mean, pass_at, near_at):
    if mean >= pass_at:
        return 'holds'
    if mean >= near_at:
        return 'near'
    return 'fails'


# recall_score_mean for each seed of one size, noise, method and setting
def recall_by_seed(rows, method, config, size, noise):
    found = {}
    for r in rows:
        if (r['method'] == method and split_label(r['config'])[0] == config
                and size_of(r['dataset']) == size and int(r['noise_pct']) == noise):
            found[int(r['seed'])] = float(r['recall_score_mean'])
    return found


# every (method, config, role) that the test run used for one size
def settings_for(rows, size):
    seen = set()
    for r in rows:
        if size_of(r['dataset']) == size and r['method'] in TUNED:
            config, role = split_label(r['config'])
            seen.add((r['method'], config, role))
    return sorted(seen, key=lambda s: (TUNED.index(s[0]), ROLE_ORDER[s[2]]))


# the mean of a list
def mean(values):
    return sum(values) / len(values)


# a number with 4 decimals, or blank
def fmt(x, digits=4):
    return '' if x is None else f'{x:.{digits}f}'


# 2. Self-check

# 1. the outcome thresholds on made-up numbers, including the edges
def self_check():
    assert outcome_for(0.90, 0.90, 0.85) == 'holds'
    assert outcome_for(0.95, 0.90, 0.85) == 'holds'
    assert outcome_for(0.8999, 0.90, 0.85) == 'near'
    assert outcome_for(0.85, 0.90, 0.85) == 'near'
    assert outcome_for(0.8499, 0.90, 0.85) == 'fails'
    # 2. the config label is split off correctly
    assert split_label('K=64,b=8,r=8,team') == ('K=64,b=8,r=8', 'team')
    assert split_label('K=64,seed=42,both') == ('K=64,seed=42', 'both')
    assert split_label('K=32,seed=42') == ('K=32,seed=42', '')
    # 3. seeds are picked by size, noise, method and setting
    fake = [{'dataset': 'n1000_seed0', 'seed': '0', 'noise_pct': '0', 'method': 'wmh_scan',
             'config': 'K=64,seed=42,team', 'recall_score_mean': '0.8'},
            {'dataset': 'n1000_seed1', 'seed': '1', 'noise_pct': '0', 'method': 'wmh_scan',
             'config': 'K=64,seed=42,team', 'recall_score_mean': '0.9'},
            {'dataset': 'n1000_seed1_noise5', 'seed': '1', 'noise_pct': '5', 'method': 'wmh_scan',
             'config': 'K=64,seed=42,team', 'recall_score_mean': '0.1'},
            {'dataset': 'n10000_seed0', 'seed': '0', 'noise_pct': '0', 'method': 'wmh_scan',
             'config': 'K=64,seed=42,both', 'recall_score_mean': '0.2'}]
    assert recall_by_seed(fake, 'wmh_scan', 'K=64,seed=42', 'n1000', 0) == {0: 0.8, 1: 0.9}
    assert recall_by_seed(fake, 'wmh_scan', 'K=64,seed=42', 'n1000', 5) == {1: 0.1}
    # 4. every input file is there
    for path in [SUMMARY_TEST, SUMMARY_VAL, COSTS_TEST, TEAM_TEST, CHOSEN_PATH, COMPARISON_TABLE]:
        assert os.path.exists(path), 'missing input: ' + path
    print('Self-check passed: outcome thresholds, label split, seed pick and input files.')


# 3. The report parts

# check our test rows against the minhash step test results
def consistency_check(test_rows):
    team_rows = read_csv(TEAM_TEST)
    team_of = {(r['dataset'], r['method'], r['config']): r for r in team_rows}
    compared = 0
    problems = []
    for r in test_rows:
        config, role = split_label(r['config'])
        if r['method'] not in TEAM_SCAN or config != TEAM_SCAN[r['method']]:
            continue
        if role not in ('team', 'both'):
            problems.append(f"{r['dataset']} {r['method']} {config}: label is '{role}', expected team or both")
            continue
        key = (r['dataset'], r['method'], config)
        if key not in team_of:
            problems.append(f'{key}: not in the team file')
            continue
        compared += 1
        for col in CHECK_COLUMNS:
            ours, theirs = float(r[col]), float(team_of[key][col])
            if abs(ours - theirs) > TOLERANCE:
                problems.append(f'{key} {col}: ours {ours!r}, team {theirs!r}')
    expected = 27 * len(TEAM_SCAN)
    if compared != expected:
        problems.append(f'compared {compared} rows, expected {expected}')
    print()
    print('1. Consistency check (team settings wmh_scan K=64 and binary_minhash K=32,')
    print(f'   {len(CHECK_COLUMNS)} columns, tolerance {TOLERANCE}, against results/synthetic/minhash/summary_test.csv)')
    if problems:
        print(f'   FAIL: {len(problems)} problem(s) in {compared} rows compared')
        for p in problems[:20]:
            print('    ', p)
    else:
        print(f'   PASS: all {compared} rows match on {", ".join(CHECK_COLUMNS)}')
    return not problems


# test and validation recall of every setting, by size
def recall_table(test_rows, val_rows, sizes, noises, pass_at, near_at, with_outcome):
    out = []
    for size in sizes:
        for noise in noises:
            for method, config, role in settings_for(test_rows, size):
                test = recall_by_seed(test_rows, method, config, size, noise)
                val = recall_by_seed(val_rows, method, config, size, noise)
                assert sorted(test) == SEEDS, (size, noise, method, config, 'test seeds', test)
                assert sorted(val) == SEEDS, (size, noise, method, config, 'val seeds', val)
                t_mean, v_mean = mean(list(test.values())), mean(list(val.values()))
                row = {'size': size, 'noise': noise, 'method': method, 'role': role,
                       'config': config,
                       'test_mean_recall_score': t_mean,
                       'test_lowest_seed_recall_score': min(test.values()),
                       'test_seed0': test[0], 'test_seed1': test[1], 'test_seed2': test[2],
                       'val_mean_recall_score': v_mean,
                       'val_lowest_seed_recall_score': min(val.values()),
                       'test_minus_val': t_mean - v_mean}
                if with_outcome:
                    row['outcome'] = outcome_for(t_mean, pass_at, near_at)
                    # flag a mean that sits on a threshold, where rounding could matter
                    for edge in (pass_at, near_at):
                        if abs(t_mean - edge) < 1e-9:
                            print(f'   Note: {size} {method} {config} test mean {t_mean!r} '
                                  f'sits on the edge {edge}.')
                out.append(row)
    return out


# print the recall table
def print_recall_table(rows, with_outcome, with_noise):
    head = f"   {'size':8s} "
    if with_noise:
        head += f"{'noise':>5s} "
    head += (f"{'method':15s} {'setting':7s} {'config':15s} {'test mean':>9s} "
             f"{'lowest':>7s} {'val mean':>8s} {'change':>7s}")
    if with_outcome:
        head += '  outcome'
    print(head)
    for r in rows:
        line = f"   {r['size']:8s} "
        if with_noise:
            line += f"{str(r['noise']) + '%':>5s} "
        line += (f"{r['method']:15s} {r['role']:7s} {r['config']:15s} "
                 f"{r['test_mean_recall_score']:9.4f} {r['test_lowest_seed_recall_score']:7.4f} "
                 f"{r['val_mean_recall_score']:8.4f} {r['test_minus_val']:+7.4f}")
        if with_outcome:
            line += '  ' + r['outcome']
        print(line)


# print the test costs for the 100000 size
def costs_table():
    costs = [c for c in read_csv(COSTS_TEST) if size_of(c['dataset']) == 'n100000']
    groups = {}
    for c in costs:
        groups.setdefault((c['method'], c['config']), []).append(c)
    test_rows = read_csv(SUMMARY_TEST)
    search_ms = {}
    for r in test_rows:
        if size_of(r['dataset']) == 'n100000':
            search_ms.setdefault((r['method'], r['config']), []).append(float(r['query_ms_median']))
    print()
    print('4. Costs on test, size 100000 (mean of the 3 seeds)')
    print('   search ms = median search time per query; resident total MB = memory the finished')
    print('   index keeps plus the arrays a query needs; batch sign ms = signing time per profile')
    print('   when all index profiles are signed in one batch.')
    print(f"   {'method':15s} {'setting':7s} {'config':16s} {'search ms':>9s} "
          f"{'resident total MB':>17s} {'batch sign ms':>13s}")
    keys = sorted(groups, key=lambda k: (ALL_METHODS.index(k[0]), ROLE_ORDER[split_label(k[1])[1]]))
    for key in keys:
        cs = groups[key]
        assert len(cs) == 3 and len(search_ms[key]) == 3, key
        config, role = split_label(key[1])
        print(f"   {key[0]:15s} {role:7s} {config:16s} {mean(search_ms[key]):9.3f} "
              f"{mean([float(c['measured_resident_total_bytes']) for c in cs]) / 1e6:17.2f} "
              f"{mean([float(c['batch_sign_ms_per_profile']) for c in cs]):13.4f}")


# print the comparison step test results for the 100000 size
def comparison_table(outcome_rows):
    rows = [r for r in read_csv(COMPARISON_TABLE) if r['n_index'] == '100000']
    print()
    print('5. Comparison notebook, test, size 100000 (mean of the 3 seeds,')
    print('   from results/synthetic/comparison/comparison_table_test.csv)')
    print(f"   {'method':17s} {'recall_score':>12s} {'recall_id':>9s} {'query ms':>8s} {'speedup':>8s}")
    for r in rows:
        print(f"   {r['method']:17s} {float(r['recall_score_mean']):12.4f} "
              f"{float(r['recall_id_mean']):9.4f} {float(r['query_ms_median']):8.3f} "
              f"{float(r['speedup']):8.1f}")
    # the same LSH setting also ran in this project's test run
    for v in outcome_rows:
        if v['size'] == 'n100000' and v['method'] == 'lsh_rerank' and v['config'] == 'K=64,b=8,r=8':
            print(f"   (This project's test run gave lsh_rerank K=64,b=8,r=8 a recall_score of "
                  f"{v['test_mean_recall_score']:.4f} at this size.)")


# one sentence about one size
def size_sentence(size, rows):
    rows = [r for r in rows if r['size'] == size]
    chosen = [r for r in rows if r['role'] in ('chosen', 'both')]
    by_outcome = {'holds': [], 'near': [], 'fails': []}
    for r in chosen:
        by_outcome[r['outcome']].append(f"{r['method']} {r['config']} ({r['test_mean_recall_score']:.3f})")
    parts = []
    for word, label in [('holds', 'held'), ('near', 'were near'), ('fails', 'failed')]:
        parts.append(f"{label}: {', '.join(by_outcome[word]) if by_outcome[word] else 'none'}")
    # compare each chosen setting with the team setting it replaced
    worse, better = [], []
    for r in rows:
        if r['role'] != 'chosen':
            continue
        team = [t for t in rows if t['method'] == r['method'] and t['role'] == 'team']
        if not team:
            continue
        diff = r['test_mean_recall_score'] - team[0]['test_mean_recall_score']
        text = f"{r['method']} {r['config']} vs {team[0]['config']} ({diff:+.3f})"
        (worse if diff < 0 else better).append(text)
    if not worse and not better:
        swap = 'no chosen setting replaced a team setting at this size'
    elif worse:
        swap = 'did worse than the team setting it replaced: ' + ', '.join(worse)
    else:
        swap = 'no chosen setting did worse than the team setting it replaced (' + ', '.join(better) + ')'
    return f"Size {size[1:]}: chosen settings {'; '.join(parts)}; {swap}."


# print the test results by size, next to the validation results
def run():
    main()


# read the results and print every table
def main():
    self_check()
    chosen = json.load(open(CHOSEN_PATH))
    pass_at, near_at = chosen['pass_recall_score'], chosen['near_recall_score']
    test_rows = read_csv(SUMMARY_TEST)
    val_rows = read_csv(SUMMARY_VAL)
    assert all(r['split'] == 'test' for r in test_rows)
    assert all(r['split'] == 'val' for r in val_rows)

    consistent = consistency_check(test_rows)

    print()
    print('2. Test thresholds from chosen_settings.json:')
    print('   "' + chosen['test_thresholds'] + '"')
    print('   Clean datasets, mean of the 3 seeds. recall = recall_score_mean. lowest = lowest seed.')
    print('   change = test mean minus validation mean. setting: chosen = chosen on validation,')
    print('   team = team original, both = the two are the same.')
    clean = recall_table(test_rows, val_rows, SIZES, [0], pass_at, near_at, with_outcome=True)
    print_recall_table(clean, with_outcome=True, with_noise=False)

    # check the validation means against the numbers chosen in the settings file
    for r in clean:
        where = chosen['chosen_by_size'] if r['role'] in ('chosen', 'both') else \
            chosen['team_original']['validation_by_size']
        saved = where[r['size']][r['method']]['mean_recall_score']
        if abs(saved - r['val_mean_recall_score']) > TOLERANCE:
            print(f"   Note: {r['size']} {r['method']} {r['config']} validation mean "
                  f"{r['val_mean_recall_score']:.6f} differs from chosen_settings.json {saved:.6f}")

    os.makedirs(FINAL, exist_ok=True)
    with open(OUTCOMES_OUT, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=OUTCOME_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for r in clean:
            writer.writerow(r)

    print()
    print('3. Noisy datasets (no outcomes: the thresholds are for clean data). Mean of the 3 seeds.')
    noisy = recall_table(test_rows, val_rows, NOISY_SIZES, NOISES, pass_at, near_at, with_outcome=False)
    print_recall_table(noisy, with_outcome=False, with_noise=True)

    costs_table()
    comparison_table(clean)

    print()
    print('Summary')
    print('  Consistency check with the team test run:', 'PASS' if consistent else 'FAIL')
    for size in SIZES:
        print(' ', size_sentence(size, clean))
    print('  Saved', os.path.relpath(OUTCOMES_OUT, PROJECT).replace('\\', '/'))
    return 0 if consistent else 1


if __name__ == '__main__':
    sys.exit(main())
