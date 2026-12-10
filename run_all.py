"""Runs the whole project, in this order:

  1. tissues      make the tissues and profiles (needs simspace)
  2. splits       Yash: split.json for every dataset
  3. minhash      Shaker: signatures, checks, signature scans, pick K
  4. lsh          Sai: tune LSH on one dataset, then run it on all of them
  5. exact        Yash: exact search (the answer key)
  6. team         Yash: everyone's results in one table, plus plots
  7. comparison   Sai: LSH vs k-means, k-d tree, HNSW, FAISS
  8. hexagon      Shaker: hexagonal ring profiles (arrangement test, region agreement, cost, fast search)

Examples
  python run_all.py --folder /content/drive/MyDrive/project
  python run_all.py --folder ./project --steps minhash lsh
  python run_all.py --folder ./project --steps hexagon
"""
import argparse
import os
import sys
import time

STEPS = ['tissues', 'splits', 'minhash', 'lsh', 'exact', 'team', 'comparison', 'hexagon']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folder', default=os.environ.get('SKETCHSEARCH_FOLDER', '/content/drive/MyDrive/project'),
                   help='project folder (has data/ and results/)')
    p.add_argument('--data-source', default='synthetic', choices=['synthetic', 'real'])
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--steps', nargs='+', default=None, choices=STEPS,
                   help='which steps to run (default: all; tissues only for synthetic)')
    a = p.parse_args()

    # the files read these when they are imported, so set them first
    os.environ['SKETCHSEARCH_FOLDER'] = a.folder
    os.environ['SKETCHSEARCH_DATA_SOURCE'] = a.data_source
    os.environ['SKETCHSEARCH_SPLIT'] = a.split
    if 'ipykernel' not in sys.modules:
        os.environ.setdefault('MPLBACKEND', 'Agg')     # save the plots without opening windows

    steps = a.steps
    if steps is None:
        steps = [s for s in STEPS if s != 'tissues' or a.data_source == 'synthetic']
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
        elif step == 'hexagon':
            from sketchsearch import hexagon
            hexagon.run()
        print(f'{step} took {time.perf_counter() - start:.1f} s')


if __name__ == '__main__':
    main()
