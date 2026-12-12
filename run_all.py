"""Runs the whole project, in this order:

  1. tissues      make the tissues and profiles (needs simspace)
  2. splits       Yash: split.json for every dataset
  3. minhash      Shaker: signatures, checks, signature scans, pick K
  4. lsh          Sai: tune LSH on one dataset, then run it on all of them
  5. exact        Yash: exact search (the answer key)
  6. team         Yash: everyone's results in one table, plus plots
  7. comparison   Sai: LSH vs k-means, k-d tree, HNSW, FAISS
  8. settings     Shaker: the LSH setting for each dataset size (validation only)
  9. costs        Shaker: every method with one cost rule (Table 1); with --split test, also
                  the test report and region agreement by group
 10. hexagon      Shaker: hexagonal ring profiles (arrangement test, region agreement, cost, fast search)
 11. types        Shaker: 50 and 200 cell types (Section 4.2). Takes hours, so it runs only
                  when asked for: --steps types

Examples
  python run_all.py --folder /content/drive/MyDrive/project
  python run_all.py --folder ./project --steps minhash lsh
  python run_all.py --folder ./project --steps hexagon
  python run_all.py --folder ./project --steps types
"""
import argparse
import os
import sys
import time

STEPS = ['tissues', 'splits', 'minhash', 'lsh', 'exact', 'team', 'comparison', 'settings', 'costs', 'hexagon', 'types']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folder', default=os.environ.get('SKETCHSEARCH_FOLDER', './project'),
                   help='project folder (has data/ and results/)')
    p.add_argument('--data-source', default='synthetic', choices=['synthetic', 'real'])
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--steps', nargs='+', default=None, choices=STEPS,
                   help='which steps to run (default: all but types; tissues, settings and costs only for synthetic)')
    a = p.parse_args()

    # the files read these when they are imported, so set them first
    os.environ['SKETCHSEARCH_FOLDER'] = a.folder
    os.environ['SKETCHSEARCH_DATA_SOURCE'] = a.data_source
    os.environ['SKETCHSEARCH_SPLIT'] = a.split
    if 'ipykernel' not in sys.modules:
        os.environ.setdefault('MPLBACKEND', 'Agg')     # save the plots without opening windows

    steps = a.steps
    if steps is None:
        steps = [s for s in STEPS if (s not in ('tissues', 'settings', 'costs') or a.data_source == 'synthetic')
                 and s != 'types']
    if a.split == 'test':
        print('NOTE: SPLIT = test. We only run test once, at the end, after the settings are fixed on val.')

    for step in STEPS:                 # always go in our run order
        if step not in steps:
            continue
        print('\n' + '=' * 70 + '\n' + step + '\n' + '=' * 70)
        start = time.perf_counter()
        # import each part right before it runs so it sees the files the earlier parts made
        if step == 'tissues':
            from sketchsearch import tissues
            tissues.run()
        elif step == 'splits':
            from sketchsearch import exact, shared
            shared.self_check()
            exact.make_splits()
        elif step == 'minhash':
            from sketchsearch import minhash
            minhash.run()
        elif step == 'lsh':
            from sketchsearch import lsh
            lsh.run()
        elif step == 'exact':
            from sketchsearch import exact
            exact.run_exact()
        elif step == 'team':
            from sketchsearch import exact
            exact.team_table()
        elif step == 'comparison':
            from sketchsearch import comparison
            comparison.run()
        elif step == 'settings':
            if a.split == 'val':
                from sketchsearch import banding, settings
                banding.run()
                settings.run()
            else:
                print('the settings are picked on val; nothing to do for test')
        elif step == 'costs':
            from sketchsearch import costs
            costs.run(a.split)
            if a.split == 'test':
                from sketchsearch import test_report, region_by_group
                test_report.run()
                region_by_group.run()
        elif step == 'hexagon':
            from sketchsearch import hexagon
            hexagon.run()
        elif step == 'types':
            from sketchsearch import types_suite
            types_suite.run(a.split)
        print(f'{step} took {time.perf_counter() - start:.1f} s')


if __name__ == '__main__':
    main()
