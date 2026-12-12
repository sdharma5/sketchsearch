"""Shaker's part: the chosen setting for each dataset size.
run() collects them from the validation results into chosen_settings.json."""

# How it works
# Reads only validation results:
#   results/synthetic/minhash/summary_val.csv     (signature scan, K = 32, 64, 128)
#   results/synthetic/minhash/chosen_K.json       (team original K choice)
#   results/synthetic/banding/banding_val.csv     (LSH banding, per seed)
#   results/synthetic/banding/chosen_banding.json (LSH choice per size)
#
# Writes results/synthetic/chosen_settings.json. Nothing from the test split is
# opened or computed here.
#
# Self-check first: the K chosen for the 10000 size must equal chosen_K.json
# (wmh_scan 64, binary_minhash 32), and the banding means must match
# chosen_banding.json.
#
# Run:  python -m sketchsearch.settings

import csv
import datetime
import json
import os
import subprocess
import sys

from .shared_any import PROJECT

SPLIT = 'val'                  # never 'test' in this module
RESULTS = PROJECT + '/results/synthetic'
MINHASH_CSV = RESULTS + '/minhash/summary_val.csv'
CHOSEN_K_JSON = RESULTS + '/minhash/chosen_K.json'
BANDING_CSV = RESULTS + '/banding/banding_val.csv'
BANDING_JSON = RESULTS + '/banding/chosen_banding.json'
OUT_PATH = RESULTS + '/chosen_settings.json'

SIZES = ['n1000', 'n10000', 'n100000']
SEEDS = ['0', '1', '2']
NOISY_SIZES = ['n1000', 'n10000']      # noisy datasets exist only for these sizes
SCAN_METHODS = ['wmh_scan', 'binary_minhash']
K_VALUES = [32, 64, 128]
PASS_RECALL = 0.90
NEAR_RECALL = 0.85
TOLERANCE = 1e-9

TEAM_K = {'wmh_scan': 64, 'binary_minhash': 32}
TEAM_LSH = 'K=64,b=8,r=8'

RULES = {
    'target': 'Every choice aims for a mean recall_score of at least 0.90 on the validation '
              'split, averaged over the 3 seeds of a size. Clean datasets only (noise 0).',
    'signature_scan_K': 'For each method (wmh_scan, binary_minhash) and each size, take the '
                        'smallest K in [32, 64, 128] whose mean recall_score over the 3 seeds is '
                        'at least 0.90. If none reaches 0.90, use K=128.',
    'lsh': 'For each size, keep K=64, b=8, r=8 unless it does not reach 0.90, or another '
           'setting that reaches 0.90 checks at most half as many candidates. In those cases '
           'take the setting that reaches 0.90 with the smallest candidate fraction (ties: '
           'smaller K). Copied from results/synthetic/banding/chosen_banding.json.',
    'noisy_datasets': 'Noisy datasets (5, 10 and 20 percent noise, sizes 1000 and 10000 only) '
                      'use the same per-size choice as the clean data of that size. No setting '
                      'was tuned on noisy data.',
    'team_original': 'The team original settings (wmh_scan K=64, binary_minhash K=32, LSH K=64, '
                     'b=8, r=8) are kept unchanged on every size, for comparison.',
    'close_call': 'A choice is marked as a close call if its lowest single-seed validation '
                  'recall_score is below 0.90, even when the 3-seed mean reaches 0.90.',
}

TEST_THRESHOLDS = (
    'The test split evaluates every chosen per-size setting and every team original setting '
    'on all 27 datasets. A setting holds if its mean test recall_score is >= 0.90, is near if '
    'it is between 0.85 and 0.90, and fails if it is below 0.85. All three outcomes are reported.'
)


# read a csv file into a list of rows
def read_csv(path):
    f = open(path, 'r', newline='')
    rows = list(csv.DictReader(f))
    f.close()
    for row in rows:
        if row['split'] != SPLIT:
            raise SystemExit('ERROR: ' + path + ' has a row from split ' + row['split'])
    return rows


# read a json file
def read_json(path):
    f = open(path, 'r')
    out = json.load(f)
    f.close()
    return out


# the size part of a dataset name, like n10000
def size_of(dataset):
    return dataset.split('_')[0]


# mean over the 3 seeds, the lowest single seed, and each seed's value
def seed_stats(rows, what):
    if sorted(r['seed'] for r in rows) != SEEDS:
        raise SystemExit('ERROR: expected one row per seed ' + str(SEEDS) + ' for ' + what +
                         ', found seeds ' + str(sorted(r['seed'] for r in rows)))
    scores = [float(r['recall_score_mean']) for r in rows]
    out = {'mean_recall_score': sum(scores) / len(scores),
           'lowest_seed_recall_score': min(scores),
           'recall_score_by_seed': {r['seed']: float(r['recall_score_mean']) for r in rows}}
    if 'candidate_fraction_mean' in rows[0]:
        out['mean_candidate_fraction'] = (sum(float(r['candidate_fraction_mean']) for r in rows) /
                                          len(rows))
    return out


# mean and lowest recall of one signature scan setting over the 3 seeds
def scan_stats(scan_rows, method, size, K):
    config = 'K=' + str(K) + ',seed=42'
    picked = [r for r in scan_rows
              if r['method'] == method and size_of(r['dataset']) == size
              and r['noise_pct'] == '0' and r['config'] == config]
    stats = seed_stats(picked, method + ' ' + size + ' ' + config)
    stats.pop('mean_candidate_fraction', None)      # a full scan always checks everything
    return stats


# smallest K whose mean recall_score reaches the target, else 128
def choose_K(scan_rows, method, size):
    for K in K_VALUES:
        stats = scan_stats(scan_rows, method, size, K)
        if stats['mean_recall_score'] >= PASS_RECALL:
            return K, stats, False
    return 128, scan_stats(scan_rows, method, size, 128), True


# mean and lowest recall of one LSH setting over the 3 seeds
def lsh_stats(band_rows, size, config):
    picked = [r for r in band_rows if size_of(r['dataset']) == size and r['config'] == config]
    return seed_stats(picked, 'lsh_rerank ' + size + ' ' + config)


# the code version, recorded in the output; empty when git or the repository is missing
def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=here, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=here, text=True,
                                         stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return '', False
    return commit, status.strip() != ''


# check that the 10000 size gives the saved choices
def self_check(scan_rows, band_rows, banding):
    problems = []

    # 1. the 10000 size must give the team's chosen_K.json
    chosen_K = read_json(CHOSEN_K_JSON)['chosen']
    for method in SCAN_METHODS:
        K = choose_K(scan_rows, method, 'n10000')[0]
        if K != chosen_K[method] or K != TEAM_K[method]:
            problems.append(method + ' n10000: rule picks K=' + str(K) + ', chosen_K.json has K=' +
                            str(chosen_K[method]))

    # 2. the per-seed banding file must give the same means as chosen_banding.json
    for size in SIZES:
        for config, saved in banding['by_size'][size]['means'].items():
            got = lsh_stats(band_rows, size, config)
            for key in ['recall_score', 'candidate_fraction']:
                diff = abs(got['mean_' + key] - saved[key])
                if diff > TOLERANCE:
                    problems.append(size + ' ' + config + ' ' + key + ': banding_val.csv gives ' +
                                    repr(got['mean_' + key]) + ', chosen_banding.json has ' +
                                    repr(saved[key]))

    # 3. every input is from the validation split
    if banding['split'] != SPLIT:
        problems.append(BANDING_JSON + ' is for split ' + banding['split'])

    if problems:
        print('SELF-CHECK FAILED:')
        for p in problems:
            print('  ', p)
        raise SystemExit('Stopping: the chosen settings would not match the earlier choices.')
    print('Self-check passed: n10000 gives wmh_scan K=64 and binary_minhash K=32 (same as',
          'chosen_K.json); banding_val.csv means match chosen_banding.json; all inputs are validation.')


# one setting with its validation numbers
def setting_entry(method, config, stats, extra=None):
    entry = {'method': method, 'config': config}
    if extra:
        entry.update(extra)
    entry.update(stats)
    entry['close_call'] = stats['lowest_seed_recall_score'] < PASS_RECALL
    return entry


# collect the chosen setting for each size into chosen_settings.json
def run():
    main()


# pick the setting for each size and save it
def main():
    if SPLIT != 'val':
        raise SystemExit('This module only uses the validation split.')

    scan_rows = read_csv(MINHASH_CSV)
    band_rows = read_csv(BANDING_CSV)
    banding = read_json(BANDING_JSON)

    self_check(scan_rows, band_rows, banding)

    # chosen per-size choices
    chosen = {}
    for size in SIZES:
        chosen[size] = {}
        for method in SCAN_METHODS:
            K, stats, nothing_passes = choose_K(scan_rows, method, size)
            chosen[size][method] = setting_entry(method, 'K=' + str(K) + ',seed=42', stats,
                                                 {'K': K, 'nothing_passes': nothing_passes})
        b_size = banding['by_size'][size]
        config = b_size['chosen']
        parts = dict(p.split('=') for p in config.split(','))
        chosen[size]['lsh_rerank'] = setting_entry(
            'lsh_rerank', config, lsh_stats(band_rows, size, config),
            {'K': int(parts['K']), 'b': int(parts['b']), 'r': int(parts['r']),
             'reason': b_size['reason'], 'nothing_passes': b_size['nothing_passes']})

    # team original settings, with their validation numbers on each size
    team = {}
    for size in SIZES:
        team[size] = {}
        for method in SCAN_METHODS:
            K = TEAM_K[method]
            team[size][method] = setting_entry(method, 'K=' + str(K) + ',seed=42',
                                               scan_stats(scan_rows, method, size, K), {'K': K})
        team[size]['lsh_rerank'] = setting_entry('lsh_rerank', TEAM_LSH,
                                                 lsh_stats(band_rows, size, TEAM_LSH),
                                                 {'K': 64, 'b': 8, 'r': 8})

    # every dataset (clean and noisy) and the settings it gets; the dataset
    # names come from the validation summary, which covers all 27 datasets
    datasets = sorted(set(r['dataset'] for r in scan_rows),
                      key=lambda d: (SIZES.index(size_of(d)), d))
    for d in datasets:
        if size_of(d) not in SIZES or ('noise' in d and size_of(d) not in NOISY_SIZES):
            raise SystemExit('ERROR: unexpected dataset ' + d)
    by_dataset = {}
    for d in datasets:
        size = size_of(d)
        by_dataset[d] = {
            'size': size,
            'chosen': {m: chosen[size][m]['config'] for m in chosen[size]},
            'team_original': {m: team[size][m]['config'] for m in team[size]},
        }

    # the test jobs: each distinct (method, config) once per dataset
    jobs = {}
    for size in SIZES:
        runs = []
        for method in SCAN_METHODS + ['lsh_rerank']:
            roles = {}
            for role, table in [('chosen', chosen), ('team_original', team)]:
                roles.setdefault(table[size][method]['config'], []).append(role)
            for config, r in roles.items():
                runs.append({'method': method, 'config': config, 'roles': r})
        jobs[size] = runs

    close_calls = []
    for size in SIZES:
        for method, entry in chosen[size].items():
            if entry['close_call']:
                close_calls.append(size + ' ' + method + ' ' + entry['config'])

    commit, dirty = git_commit()
    out = {
        'date': datetime.date.today().isoformat(),
        'git_commit': commit,
        'git_uncommitted_changes': dirty,
        'split_used': SPLIT,
        'test_split_opened': False,
        'inputs': [MINHASH_CSV.replace(PROJECT + '/', ''), CHOSEN_K_JSON.replace(PROJECT + '/', ''),
                   BANDING_CSV.replace(PROJECT + '/', ''), BANDING_JSON.replace(PROJECT + '/', '')],
        'pass_recall_score': PASS_RECALL,
        'near_recall_score': NEAR_RECALL,
        'rules': RULES,
        'test_thresholds': TEST_THRESHOLDS,
        'chosen_by_size': chosen,
        'team_original': {
            'settings': {'wmh_scan': 'K=64,seed=42', 'binary_minhash': 'K=32,seed=42',
                         'lsh_rerank': TEAM_LSH},
            'source': 'results/synthetic/minhash/chosen_K.json (scan K); LSH K=64, b=8, r=8',
            'validation_by_size': team,
        },
        'datasets': by_dataset,
        'test_settings_by_size': jobs,
        'close_calls': close_calls,
    }
    f = open(OUT_PATH, 'w')
    json.dump(out, f, indent=1)
    f.close()

    # plain-English summary
    print()
    print('Saved', OUT_PATH)
    print('Commit', commit[:10] + (' (with uncommitted changes)' if dirty else ''), 'on', out['date'])
    print()
    header = (f"{'size':8s} {'kind':14s} {'method':15s} {'setting':16s} "
              f"{'mean recall':>11s} {'lowest seed':>11s} {'cand frac':>9s}  note")
    print(header)
    print('-' * len(header))
    for size in SIZES:
        for kind, table in [('chosen', chosen), ('team original', team)]:
            for method in SCAN_METHODS + ['lsh_rerank']:
                e = table[size][method]
                cand = f"{e['mean_candidate_fraction']:9.4f}" if 'mean_candidate_fraction' in e else f"{'1 (all)':>9s}"
                notes = []
                # a mean below 0.90 is already a miss, so only say that
                if e['mean_recall_score'] < PASS_RECALL:
                    notes.append('mean below 0.90')
                elif e['close_call']:
                    notes.append('CLOSE CALL')
                if e.get('nothing_passes'):
                    notes.append('nothing reached 0.90')
                print(f"{size:8s} {kind:14s} {method:15s} {e['config']:16s} "
                      f"{e['mean_recall_score']:11.3f} {e['lowest_seed_recall_score']:11.3f} {cand}  "
                      f"{', '.join(notes)}")
        print()
    print('Noisy datasets (n1000 and n10000, noise 5/10/20) use the same settings as the clean data',
          'of their size.')
    print('CLOSE CALL = lowest single-seed validation recall_score is below 0.90.')
    if close_calls:
        print('Chosen choices that are close calls:', '; '.join(close_calls))
    else:
        print('No chosen choice is a close call.')
    print('How the test results are read:', TEST_THRESHOLDS)


if __name__ == '__main__':
    sys.exit(main())
