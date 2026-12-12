"""Shaker's part: every method on every dataset, with one cost rule.
run(split) measures recall, query time, build time, index size and memory (Table 1)."""

# How it works
# Methods: exact_weighted and exact_binary (the answer keys, timed like the
# others), and wmh_scan, binary_minhash and lsh_rerank, each with the chosen
# per-size setting and the team original setting from
# results/synthetic/chosen_settings.json. When the two settings are the same,
# the method runs once and is labelled "both".
#
# Run from the top folder of the repository (the project folder is set in config.py):
#     python -m sketchsearch.costs --split val
#     python -m sketchsearch.costs --split test
#     python -m sketchsearch.costs --split val --time-one n100000_seed0   (time one dataset, write nothing)
# It runs the 27 datasets of the main study. The data with more cell types is in
# types_suite.py.
#
# The same cost rule for every method:
#   index_bytes           every array or structure the method needs to answer a
#                         query, and nothing used only for grading (no sample labels).
#   sign_s                time to make the index signatures (0 for exact methods).
#   structure_s           time to make the bit sets, row sums or LSH buckets.
#   build_s               sign_s + structure_s.
#   measured_build_peak_bytes  the most memory needed while building the index
#                         (tracemalloc peak), measured in a separate pass so it does
#                         not slow the timed runs.
#   measured_resident_bytes  in the same separate pass: tracemalloc's current memory
#                         after the build, once everything used only during the build
#                         is deleted, minus the current memory just before it. This is
#                         what the index occupies while it answers queries. Arrays
#                         loaded before the build (counts, IDs) are not included.
#   measured_resident_total_bytes  measured_resident_bytes plus the nbytes of every
#                         array a query needs (the index_bytes list) that was loaded
#                         before the build and so is not in the measured difference.
#                         Each array is counted once.
#   query_sign_ms_median  time to make one query's signature with minhash_any.py
#                         (weighted for wmh_scan and lsh_rerank, binary for
#                         binary_minhash, 0 for exact methods), median over the queries.
#                         This is the cost when one new query is signed on its own.
#   batch_sign_ms_per_profile  sign_s * 1000 / n_index (0 for exact methods): the
#                         signing cost per profile when all profiles are signed in
#                         one batch.
# Our setting is offline: every profile, queries included, is signed once in
# advance in one batch, and queries read their saved signatures. So
# query_ms_median and query_ms_p95 stay search time only.
#   region_agreement_by10 same-region results divided by 10 for every query; an
#                         empty result counts as 0. The team's region_agreement_mean
#                         is kept unchanged next to it.
#
# Outputs, in results/synthetic/final/:
#   summary_<split>.csv      one row per dataset, method and setting (SUMMARY_COLUMNS)
#   costs_<split>.csv        the extra cost columns
#   environment_<split>.json computer and package details
#   reference/<name>_test.csv  the answer key, test run only

import argparse
import csv
import datetime
import gc
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc

import numpy as np

from .shared_any import (DATA_FOLDER, N_NEIGHBORS, PROJECT, TOP, apply_split, bit_sizes,
                    check_results, evaluate, exact_binary_search, exact_scores_for,
                    exact_weighted_search, list_datasets, load_dataset, load_results,
                    load_split, peak_memory, region_agreement, run_queries, save_results,
                    seed_and_noise, summarize, to_bits, write_summary)
from .lsh_any import build_index, index_size, lsh_search
from .minhash_any import binary_minhash, hash_for, signature_scan, weighted_minhash

DATA_SOURCE = 'synthetic'
RESULTS = PROJECT + '/results/' + DATA_SOURCE
OUT_FOLDER = RESULTS + '/final'
CHOSEN_PATH = RESULTS + '/chosen_settings.json'
VAL_REFERENCE = RESULTS + '/exact/reference'
TEST_REFERENCE = OUT_FOLDER + '/reference'
TEAM_FILES = {'wmh_scan': RESULTS + '/minhash/summary_val.csv',
              'binary_minhash': RESULTS + '/minhash/summary_val.csv',
              'lsh_rerank': RESULTS + '/lsh/summary_val.csv'}

N_DATASETS = 27
EXACT_CONFIG = {'exact_weighted': 'block_size=16384', 'exact_binary': 'bitset'}   # the team's names
TUNED_METHODS = ['wmh_scan', 'binary_minhash', 'lsh_rerank']
REFERENCE_OF = {'exact_weighted': 'exact_weighted', 'exact_binary': 'exact_binary',
                'wmh_scan': 'exact_weighted', 'binary_minhash': 'exact_binary',
                'lsh_rerank': 'exact_weighted'}
CHECK_COLUMNS = ['recall_id_mean', 'recall_score_mean', 'score_loss_mean', 'candidate_fraction_mean']
TOLERANCE = 1e-9
COST_COLUMNS = ['dataset', 'method', 'config', 'sign_s', 'structure_s', 'build_s',
                'index_bytes', 'measured_build_peak_bytes', 'measured_resident_bytes',
                'measured_resident_total_bytes', 'query_sign_ms_median',
                'batch_sign_ms_per_profile', 'region_agreement_by10']
# what a query needs, per method (the same lists as index_bytes). 'sums', 'bits',
# 'sizes', 'sigs' and 'buckets' are made by build(); 'counts' and 'ids' are
# loaded before the build.
RULE1_NEEDS = {'exact_weighted': ['counts', 'sums', 'ids'],
               'exact_binary': ['bits', 'sizes', 'ids'],
               'wmh_scan': ['sigs', 'ids'],
               'binary_minhash': ['sigs', 'ids'],
               'lsh_rerank': ['buckets', 'counts', 'sums', 'ids']}
SHOW_ADDED_FOR = 'n100000_seed0'    # print the added arrays for this dataset
# parts of what build() gives back that the finished index does not hold.
# lsh_rerank gives back its signatures only so pass 1 can check them against the
# saved file; its search uses the buckets and row sums, not the index signatures.
NOT_HELD = {'lsh_rerank': ['sigs']}
SIGN_WARMUP = 5     # same warm-up as the team's run_queries
SIZES = ['n1000', 'n10000', 'n100000']
METHOD_ORDER = ['exact_weighted', 'exact_binary', 'wmh_scan', 'binary_minhash', 'lsh_rerank']
LABEL_ORDER = ['both', 'chosen', 'team']


# 1. Small helpers

# 'K=64,b=8,r=8' -> {'K': 64, 'b': 8, 'r': 8};  'K=64,seed=42' -> {'K': 64, 'seed': 42}
def parse_config(config):
    values = {}
    for piece in config.split(','):
        key, value = piece.split('=')
        values[key] = int(value)
    return values


# list of (method, config without label, label) for one dataset
def jobs_for(name, chosen):
    settings = chosen['datasets'][name]
    jobs = [('exact_weighted', EXACT_CONFIG['exact_weighted'], 'both'),
            ('exact_binary', EXACT_CONFIG['exact_binary'], 'both')]
    for method in TUNED_METHODS:
        f = settings['chosen'][method]
        t = settings['team_original'][method]
        if f == t:
            jobs.append((method, f, 'both'))
        else:
            jobs.append((method, f, 'chosen'))
            jobs.append((method, t, 'team'))
    return jobs


# like the team's region_agreement, but every query is divided by 10 (TOP),
# and a query with no results counts as 0 instead of being left out
def region_agreement_by10(results, query_regions, index):
    region_of = {}
    for row in range(len(index['ids'])):
        region_of[int(index['ids'][row])] = int(index['regions'][row])
    agree = []
    for i in range(len(results)):
        same = 0
        for x in results[i]['result_ids']:
            if region_of[x] == int(query_regions[i]):
                same += 1
        agree.append(same / TOP)
    return sum(agree) / len(agree)


# 'K=64,b=8,r=8,both' -> 'K=64,b=8,r=8'
def strip_label(config):
    return config.rsplit(',', 1)[0]


# 2. Building each index (shared by the timed pass and the memory pass)

# gives back (what the search needs, sign_s, structure_s)
def build(method, config, index, index_profiles):
    if method == 'exact_weighted':
        start = time.perf_counter()
        sums = index['counts'].sum(axis=1, dtype=np.float64)
        return {'sums': sums}, 0.0, time.perf_counter() - start

    if method == 'exact_binary':
        start = time.perf_counter()
        bits = to_bits(index['counts'])                  # ceil(T / 64) words per profile
        sizes = bit_sizes(bits).astype(np.float64)
        return {'bits': bits, 'sizes': sizes}, 0.0, time.perf_counter() - start

    K = parse_config(config)['K']
    hash_params = hash_for(index_profiles.shape[1])          # tables sized by the data's T
    if method in ['wmh_scan', 'binary_minhash']:
        start = time.perf_counter()
        if method == 'wmh_scan':
            sigs = weighted_minhash(index_profiles, hash_params, K)
        else:
            sigs = binary_minhash(index_profiles, hash_params, K)
        return {'sigs': sigs}, time.perf_counter() - start, 0.0   # a scan has no extra structure

    if method == 'lsh_rerank':
        p = parse_config(config)
        start = time.perf_counter()
        sigs = weighted_minhash(index_profiles, hash_params, K)
        sign_s = time.perf_counter() - start
        start = time.perf_counter()
        # Sai's build_index works on Python lists of signatures (as in sai.ipynb),
        # so the list copy is part of making the buckets
        buckets_list = build_index(sigs.tolist(), p['b'], p['r'])
        sums = index['counts'].sum(axis=1, dtype=np.float64)   # the rerank needs row sums too
        structure_s = time.perf_counter() - start
        return {'buckets': buckets_list, 'sums': sums, 'sigs': sigs}, sign_s, structure_s

    raise ValueError('unknown method ' + method)


# gives back (peak bytes while building, bytes the finished index keeps, names
# of the parts the finished index keeps), with tracemalloc; not timed.
# tracemalloc keeps a record for every Python object, so the LSH builds with
# K=128 on 100000 rows need about 1.5 GB in total. If the computer runs
# short, free what we can and try again; never write a made-up number.
def measure_build_memory(method, config, index, index_profiles, tries=3):
    for attempt in range(tries):
        gc.collect()
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            held, _, _ = build(method, config, index, index_profiles)
            peak = tracemalloc.get_traced_memory()[1]
            # delete what only the build used. The Python list copy of the
            # signatures that build_index needs is already gone (nothing keeps it
            # once build_index returns); the numbers inside the bucket keys stay,
            # because the keys still point to them.
            for part in NOT_HELD.get(method, []):
                del held[part]
            gc.collect()
            after = tracemalloc.get_traced_memory()[0]
            parts = list(held.keys())
            held = None
            return max(peak - before, 0), max(after - before, 0), parts
        except MemoryError:
            held = None
            print('    out of memory while measuring', method, config, '- try', attempt + 1, 'of', tries)
        finally:
            tracemalloc.stop()
            gc.collect()
    raise SystemExit('Stopping: the computer ran out of memory while measuring the build of ' +
                     method + ' ' + config + '. Close other programs and run again.')


# the arrays a query needs that the build did not make. They were loaded
# before the build, so the measured difference does not hold them. Each array
# is counted once: either inside the measured difference or in this list.
def arrays_added(method, held_parts):
    extra = [p for p in held_parts if p not in RULE1_NEEDS[method]]
    if extra:
        raise SystemExit('ERROR: the finished ' + method + ' index keeps ' + ', '.join(extra) +
                         ', which a query does not need')
    return [p for p in RULE1_NEEDS[method] if p not in held_parts]


# everything the method needs to answer a query; no sample labels
def index_bytes_of(method, config, built, index):
    if method == 'exact_weighted':
        return index['counts'].nbytes + built['sums'].nbytes + index['ids'].nbytes
    if method == 'exact_binary':
        return built['bits'].nbytes + built['sizes'].nbytes + index['ids'].nbytes
    if method in ['wmh_scan', 'binary_minhash']:
        return built['sigs'].nbytes + index['ids'].nbytes
    # lsh_rerank: Sai's rule, which already adds counts, row sums and IDs
    return index_size(built['buckets'], parse_config(config)['r'], index, built['sums'])


# the search function of one method, for one query
def make_search(method, config, built, index, queries, file_sigs):
    if method == 'exact_weighted':
        def search(i):
            return exact_weighted_search(queries['counts'][i], index, built['sums'])
    elif method == 'exact_binary':
        q_bits = to_bits(queries['counts'])      # query bits, made only for the method that uses them
        def search(i):
            return exact_binary_search(q_bits[i], built['bits'], built['sizes'], index['ids'])
    elif method in ['wmh_scan', 'binary_minhash']:
        q_sigs = file_sigs[queries['rows']]                  # query signatures, as in the team code
        def search(i):
            return signature_scan(q_sigs[i], built['sigs'], index['ids'])
    else:
        p = parse_config(config)
        q_sigs = file_sigs[queries['rows']].tolist()         # lists, as in sai.ipynb
        def search(i):
            return lsh_search(built['buckets'], q_sigs[i], queries['counts'][i], p['b'], p['r'],
                              index, built['sums'])
    return search


# the saved signature file a method needs (none for exact search)
def signature_file(data_dir, method, config):
    if method in ['exact_weighted', 'exact_binary']:
        return None
    K = str(parse_config(config)['K'])
    if method == 'binary_minhash':
        return np.load(data_dir + '/binary_signatures_K' + K + '.npy')
    return np.load(data_dir + '/signatures_K' + K + '.npy')


# median time to sign one query with minhash_any.py; 0 for exact methods.
# Each fresh signature must equal the saved one for that query.
def query_sign_ms_median(method, config, q_profiles, saved_q_sigs, name):
    if method in ['exact_weighted', 'exact_binary']:
        return 0.0
    K = parse_config(config)['K']
    sign = binary_minhash if method == 'binary_minhash' else weighted_minhash
    hash_params = hash_for(q_profiles.shape[1])
    for i in range(min(SIGN_WARMUP, len(q_profiles))):
        sign(q_profiles[i:i + 1], hash_params, K)
    times = []
    for i in range(len(q_profiles)):
        start = time.perf_counter()
        sig = sign(q_profiles[i:i + 1], hash_params, K)
        times.append((time.perf_counter() - start) * 1000)
        if not np.array_equal(sig[0], saved_q_sigs[i]):
            raise SystemExit('ERROR: fresh ' + method + ' ' + config + ' signature of query ' +
                             str(i) + ' differs from the saved file for ' + name)
    return float(np.median(times))


# 3. One dataset

# every method on one dataset: timed build, timed queries, grading and memory
def run_dataset(name, split, chosen):
    data_dir = DATA_FOLDER + '/' + name
    data = load_dataset(data_dir)
    parts = apply_split(data, load_split(data_dir))
    index = parts['index']
    queries = parts[split]
    n_index = len(index['ids'])
    seed, noise = seed_and_noise(name)
    index_profiles = index['counts'] / N_NEIGHBORS        # input to signing, made outside the timing
    q_profiles = queries['counts'] / N_NEIGHBORS          # the same for the queries
    n_types = data['n_types']                             # T, read from the data
    query_ids = [int(x) for x in queries['ids']]

    # answer keys: from file for val; for test, the timed exact runs below make them
    refs = {}
    if split == 'val':
        path = VAL_REFERENCE + '/' + name + '_val.csv'
        for kind in ['exact_weighted', 'exact_binary']:
            refs[kind] = load_results(path, kind)
            if [r['query_id'] for r in refs[kind]] != query_ids:
                raise SystemExit('ERROR: answer key ' + kind + ' in ' + path +
                                 ' is not for the val queries of ' + name)

    jobs = jobs_for(name, chosen)
    rows = []
    costs = []

    # pass 1: timed build, timed queries, grading
    for method, config, label in jobs:
        file_sigs = signature_file(data_dir, method, config)
        built, sign_s, structure_s = build(method, config, index, index_profiles)
        if file_sigs is not None and not np.array_equal(built['sigs'], file_sigs[index['rows']]):
            raise SystemExit('ERROR: fresh ' + method + ' ' + config + ' signatures differ from '
                             'the saved file for ' + name)

        search = make_search(method, config, built, index, queries, file_sigs)
        res = run_queries(search, queries['ids'])
        check_results(res)
        peak_q = peak_memory(search, min(20, len(queries['ids'])))
        # timed after the search timing, so query_ms_median stays search only
        saved_q_sigs = None if file_sigs is None else file_sigs[queries['rows']]
        sign_ms = query_sign_ms_median(method, config, q_profiles, saved_q_sigs, name)

        if split == 'test' and method in ['exact_weighted', 'exact_binary']:
            refs[method] = res                               # the timed exact run is the answer key
        ref = refs[REFERENCE_OF[method]]
        if method in ['wmh_scan', 'binary_minhash']:
            kind = 'weighted' if method == 'wmh_scan' else 'binary'
            per_query = evaluate(ref, res, exact_scores_for(res, queries['counts'], index, kind))
        else:
            per_query = evaluate(ref, res)                   # these scores are already exact

        agree = None
        by10 = ''
        if index['regions'] is not None:
            agree = region_agreement(res, queries['regions'], index)
            by10 = region_agreement_by10(res, queries['regions'], index)

        full_config = config + ',' + label
        row = {'data_source': DATA_SOURCE, 'dataset': name, 'split': split,
               'n_index': n_index, 'n_features': n_types, 'seed': seed, 'noise_pct': noise,
               'k': TOP, 'method': method, 'config': full_config,
               'reference': REFERENCE_OF[method], 'build_s': sign_s + structure_s,
               'index_bytes': index_bytes_of(method, config, built, index),
               'peak_query_bytes': peak_q}
        row.update(summarize(per_query, res, n_index, agree))
        rows.append(row)
        costs.append({'dataset': name, 'method': method, 'config': full_config,
                      'sign_s': sign_s, 'structure_s': structure_s, 'build_s': sign_s + structure_s,
                      'index_bytes': row['index_bytes'], 'measured_build_peak_bytes': None,
                      'measured_resident_bytes': None, 'measured_resident_total_bytes': None,
                      'query_sign_ms_median': sign_ms,
                      'batch_sign_ms_per_profile': sign_s * 1000 / n_index,   # 0 for exact methods
                      'region_agreement_by10': by10})
        built = None
        search = None

    # pass 2: build memory (peak and resident), measured apart from the timed runs
    shown = []
    for (method, config, label), cost in zip(jobs, costs):
        peak, resident, parts = measure_build_memory(method, config, index, index_profiles)
        added = arrays_added(method, parts)
        for p in added:
            if p not in index:
                raise SystemExit('ERROR: ' + method + ' needs ' + p + ', which the build did not keep '
                                 'and which was not loaded before the build')
        cost['measured_build_peak_bytes'] = peak
        cost['measured_resident_bytes'] = resident
        cost['measured_resident_total_bytes'] = resident + sum(index[p].nbytes for p in added)
        shown.append((cost, parts, added))

    if name == SHOW_ADDED_FOR:
        print('  Resident total on', name, '= measured difference + arrays loaded before the build '
              '(each array counted once):')
        for cost, parts, added in shown:
            added_text = ', '.join(p + ' ' + f"{index[p].nbytes / 1e6:.3f} MB" for p in added)
            print(f"    {cost['method']:15s} {cost['config']:22s} "
                  f"measured ({', '.join(parts)}) {cost['measured_resident_bytes'] / 1e6:8.3f} MB"
                  f" + added ({added_text})"
                  f" = {cost['measured_resident_total_bytes'] / 1e6:8.3f} MB"
                  f"   [index_bytes {cost['index_bytes'] / 1e6:.3f} MB]")

    if split == 'test':
        save_results(TEST_REFERENCE + '/' + name + '_test.csv',
                     {'exact_weighted': refs['exact_weighted'], 'exact_binary': refs['exact_binary']})
    return rows, costs


# 4. Checks

# small made-up cases, no data needed
def toy_self_check():
    index = {'ids': np.array([1, 2, 3, 4]), 'regions': np.array([0, 0, 1, 1])}
    results = [{'result_ids': [1, 2, 3]}, {'result_ids': []}, {'result_ids': [3]}]
    regions = [0, 1, 1]
    by10 = region_agreement_by10(results, regions, index)
    assert abs(by10 - (0.2 + 0.0 + 0.1) / 3) < 1e-12, 'region_agreement_by10 is wrong'
    team = region_agreement(results, regions, index)
    assert team[1] is None and abs(team[0] - 2 / 3) < 1e-12, 'team region_agreement changed'
    assert parse_config('K=64,b=8,r=8') == {'K': 64, 'b': 8, 'r': 8}
    assert strip_label('K=64,seed=42,both') == 'K=64,seed=42'
    fake = {'datasets': {'d': {
        'chosen': {'wmh_scan': 'K=64,seed=42', 'binary_minhash': 'K=128,seed=42', 'lsh_rerank': 'K=64,b=8,r=8'},
        'team_original': {'wmh_scan': 'K=64,seed=42', 'binary_minhash': 'K=32,seed=42', 'lsh_rerank': 'K=64,b=8,r=8'}}}}
    labels = [(m, label) for m, c, label in jobs_for('d', fake)]
    assert labels == [('exact_weighted', 'both'), ('exact_binary', 'both'), ('wmh_scan', 'both'),
                      ('binary_minhash', 'chosen'), ('binary_minhash', 'team'), ('lsh_rerank', 'both')]
    assert arrays_added('lsh_rerank', ['buckets', 'sums']) == ['counts', 'ids']
    assert arrays_added('exact_weighted', ['sums']) == ['counts', 'ids']
    assert arrays_added('exact_binary', ['bits', 'sizes']) == ['ids']
    assert arrays_added('wmh_scan', ['sigs']) == ['ids']
    try:
        arrays_added('lsh_rerank', ['buckets', 'sums', 'sigs'])     # LSH search does not need sigs
        raise AssertionError('arrays_added let an unneeded part through')
    except SystemExit:
        pass
    print('Self-check 1 passed: region agreement by 10, config reading, chosen/team/both labels and '
          'the resident-total array lists work on small made-up cases.')


# the team's saved summaries, to check our rows against
def load_team_rows():
    team = {}
    for method, path in TEAM_FILES.items():
        f = open(path, 'r', newline='')
        for row in csv.DictReader(f):
            if row['method'] == method:
                team[(row['dataset'], row['method'], row['config'])] = row
        f.close()
    return team


# val only: team-original rows must match the saved team summaries; exact must be perfect
def check_rows(rows, team):
    problems = []
    for row in rows:
        method = row['method']
        label = row['config'].rsplit(',', 1)[1]
        if method in ['exact_weighted', 'exact_binary']:
            for col in ['recall_id_mean', 'recall_score_mean']:
                if abs(float(row[col]) - 1.0) > TOLERANCE:
                    problems.append(row['dataset'] + ' ' + method + ' ' + col + ' = ' + repr(row[col]))
            continue
        if label not in ['team', 'both']:
            continue
        key = (row['dataset'], method, strip_label(row['config']))
        if key not in team:
            problems.append(str(key) + ' has no row in ' + TEAM_FILES[method])
            continue
        for col in CHECK_COLUMNS:
            if abs(float(row[col]) - float(team[key][col])) > TOLERANCE:
                problems.append(str(key) + ' ' + col + ': got ' + repr(row[col]) +
                                ', saved ' + team[key][col])
    if problems:
        print('SELF-CHECK FAILED:')
        for p in problems[:20]:
            print('  ', p)
        raise SystemExit('Stopping: the team-original settings do not reproduce the saved team results.')


# the code version, for the environment file; empty when git or the repository is missing
def git_output(args):
    try:
        done = subprocess.run(['git'] + args, cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True)
    except OSError:
        return 1, ''
    return done.returncode, done.stdout.strip()


# 5. Environment

# the name of the processor, for the environment file
def cpu_name():
    try:
        if sys.platform == 'win32':
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        if sys.platform == 'darwin':
            return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                  capture_output=True, text=True).stdout.strip()
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


# the number of physical cores, for the environment file
def physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False)
    except Exception:
        pass
    if sys.platform == 'win32':
        try:
            out = subprocess.run(['powershell', '-NoProfile', '-Command',
                                  '(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum'],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
            return int(out)
        except Exception:
            pass
    return None


# the machine, versions and code version, saved next to the results
def environment(split):
    _, commit = git_output(['rev-parse', 'HEAD'])
    _, changes = git_output(['status', '--porcelain'])
    return {
        'date': datetime.date.today().isoformat(),
        'utc_time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'split': split,
        'git_commit': commit,
        'git_uncommitted_changes': changes != '',
        'python': platform.python_version(),
        'packages': {'numpy': np.__version__},
        'platform': platform.platform(),
        'cpu_name': cpu_name(),
        'cpu_cores_physical': physical_cores(),
        'cpu_cores_logical': os.cpu_count(),
    }


# 6. Output

# save the cost rows of every method
def write_costs(path, costs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=COST_COLUMNS)
    writer.writeheader()
    for c in costs:
        writer.writerow(c)
    f.close()


# the mean of the filled values, or None if there are none
def mean_or_blank(values):
    good = [float(v) for v in values if v != '' and v is not None]
    if len(good) == 0:
        return None
    return sum(good) / len(good)


# per size, clean datasets only, mean of the 3 seeds
def print_table(rows, costs):
    cost_of = {(c['dataset'], c['method'], c['config']): c for c in costs}
    print()
    print('Mean of the 3 clean datasets of each size. recall = recall_score_mean '
          '(binary methods are graded against the binary answer key).')
    print('region = team way (divide by results returned, skip empty); region/10 = divide by 10, empty = 0.')
    print('peak MB = measured most memory while building; resid MB = measured memory the finished index '
          'keeps; resid total MB = resid MB + the arrays a query needs that were loaded before the build.')
    print('sign ms = time to sign one new query on its own (median); batch sign ms/profile = signing '
          'time per profile when all index profiles are signed in one batch.')
    header = (f"{'method':15s} {'setting':7s} {'config':16s} {'recall':>6s} {'query ms':>8s} "
              f"{'build s':>8s} {'index MB':>9s} {'peak MB':>9s} {'resid MB':>9s} {'resid total MB':>14s} "
              f"{'sign ms':>8s} {'batch sign ms/profile':>21s} {'region':>6s} {'reg/10':>6s}")
    for size in SIZES:
        picked = [r for r in rows if r['dataset'].split('_')[0] == size and str(r['noise_pct']) == '0']
        if not picked:
            continue
        print()
        print(size + ' (' + str(len(set(r['dataset'] for r in picked))) + ' datasets)')
        print(header)
        groups = {}
        for r in picked:
            config = strip_label(r['config'])
            label = r['config'].rsplit(',', 1)[1]
            groups.setdefault((r['method'], label, config), []).append(r)
        keys = sorted(groups, key=lambda k: (METHOD_ORDER.index(k[0]), LABEL_ORDER.index(k[1])))
        for key in keys:
            g = groups[key]
            cs = [cost_of[(r['dataset'], r['method'], r['config'])] for r in g]
            region = mean_or_blank([r.get('region_agreement_mean', '') for r in g])
            by10 = mean_or_blank([c['region_agreement_by10'] for c in cs])
            print(f"{key[0]:15s} {key[1]:7s} {key[2]:16s} "
                  f"{mean_or_blank([r['recall_score_mean'] for r in g]):6.3f} "
                  f"{mean_or_blank([r['query_ms_median'] for r in g]):8.3f} "
                  f"{mean_or_blank([r['build_s'] for r in g]):8.3f} "
                  f"{mean_or_blank([r['index_bytes'] for r in g]) / 1e6:9.2f} "
                  f"{mean_or_blank([c['measured_build_peak_bytes'] for c in cs]) / 1e6:9.2f} "
                  f"{mean_or_blank([c['measured_resident_bytes'] for c in cs]) / 1e6:9.2f} "
                  f"{mean_or_blank([c['measured_resident_total_bytes'] for c in cs]) / 1e6:14.2f} "
                  f"{mean_or_blank([c['query_sign_ms_median'] for c in cs]):8.3f} "
                  f"{mean_or_blank([c['batch_sign_ms_per_profile'] for c in cs]):21.4f} "
                  f"{region if region is not None else float('nan'):6.3f} "
                  f"{by10 if by10 is not None else float('nan'):6.3f}")
    print()
    print('Query times are search only: in our offline setting all profiles are signed once in advance; '
          'batch signing cost per profile is shown separately.')


# 7. Main

# run every method on every dataset of the main study, for one split
def run(split='val'):
    main(['--split', split])


# run every method on every dataset of one split, check and save
def main(argv=None):
    parser = argparse.ArgumentParser(description='Run every method on every dataset with one cost rule.')
    parser.add_argument('--split', required=True, choices=['val', 'test'])
    parser.add_argument('--time-one', metavar='DATASET',
                        help='val only: run one dataset, print how long it took, write nothing')
    args = parser.parse_args(argv)
    split = args.split

    if split == 'test':
        if args.time_one:
            raise SystemExit('Refusing: --time-one only works with --split val.')

    toy_self_check()

    f = open(CHOSEN_PATH, 'r')
    chosen = json.load(f)
    f.close()
    names = list_datasets(DATA_FOLDER)
    if len(names) != N_DATASETS:
        raise SystemExit('ERROR: expected ' + str(N_DATASETS) + ' datasets, found ' + str(len(names)))
    missing = [n for n in names if n not in chosen['datasets']]
    if missing:
        raise SystemExit('ERROR: no chosen settings for ' + ', '.join(missing))
    team = load_team_rows() if split == 'val' else None

    if args.time_one:
        start = time.perf_counter()
        rows, costs = run_dataset(args.time_one, split, chosen)
        check_rows(rows, team)
        print(args.time_one, 'took', round(time.perf_counter() - start, 1), 's for',
              len(rows), 'method/setting rows (self-check passed, nothing written).')
        for r, c in zip(rows, costs):
            print(f"  {r['method']:15s} {r['config']:22s} sign {c['sign_s']:6.2f} s  "
                  f"structure {c['structure_s']:6.2f} s  recall_score {r['recall_score_mean']:.4f}")
        return

    total_start = time.perf_counter()
    all_rows = []
    all_costs = []
    for n, name in enumerate(names):
        start = time.perf_counter()
        rows, costs = run_dataset(name, split, chosen)
        if split == 'val':
            check_rows(rows, team)
            if n == 0:
                print('Self-check 2 passed on', name, ': team-original rows match the saved team '
                      'summaries within', TOLERANCE, 'and exact methods have recall 1.0.')
        all_rows.extend(rows)
        all_costs.extend(costs)
        print(f"  {name:22s} {len(rows)} rows in {time.perf_counter() - start:6.1f} s")

    if split == 'val':
        print('Self-check 2 passed on all', len(names), 'datasets.')

    summary_path = OUT_FOLDER + '/summary_' + split + '.csv'
    costs_path = OUT_FOLDER + '/costs_' + split + '.csv'
    env_path = OUT_FOLDER + '/environment_' + split + '.json'
    write_summary(summary_path, all_rows)
    write_costs(costs_path, all_costs)
    f = open(env_path, 'w')
    json.dump(environment(split), f, indent=1)
    f.close()

    print_table(all_rows, all_costs)
    minutes = (time.perf_counter() - total_start) / 60
    print()
    print('Summary: ran', len(all_rows), 'method/setting rows on', len(names), 'datasets of the',
          split, 'split in', round(minutes, 1), 'minutes.')
    if split == 'val':
        print('The team-original settings gave the same recall, score loss and candidate fraction as '
              'the saved team results, and both exact scans found every answer.')
    else:
        print('The test answer keys were made by the timed exact scans and saved in', TEST_REFERENCE)
    print('Saved', summary_path)
    print('Saved', costs_path)
    print('Saved', env_path)


if __name__ == '__main__':
    main()
