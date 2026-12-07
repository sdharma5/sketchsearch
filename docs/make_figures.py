"""Makes the logo and the overview figure on the docs home page.

run from the repo folder:  python docs/make_figures.py
"""
import csv
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '_static')
DATA = os.path.join(HERE, 'notebooks', 'tutorials', 'data', 'example_cells.csv')
os.makedirs(OUT, exist_ok=True)
COLORS = plt.get_cmap('tab10').colors


def read(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


# logo: a little patch of colored cells next to the name
fig = plt.figure(figsize=(3.2, 0.9), dpi=200)
ax = fig.add_axes([0, 0, 0.3, 1])
rng = np.random.default_rng(3)
pts = rng.uniform(0, 1, (40, 2))
ax.scatter(pts[:, 0], pts[:, 1], s=28, c=[COLORS[i % 4] for i in range(40)], edgecolors='white', linewidths=0.4)
ax.add_patch(Circle((0.5, 0.5), 0.28, fill=False, lw=1.6, color='white'))
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 1.05)
ax.axis('off')
fig.text(0.33, 0.5, 'sketchsearch', va='center', ha='left', fontsize=19, color='white', fontweight='bold')
fig.savefig(os.path.join(OUT, 'logo.png'), transparent=True)
plt.close(fig)

# overview figure: cells -> profile -> signature and bands -> similar neighborhoods
cells = read(DATA)
x = cells['x'].astype(float)
y = cells['y'].astype(float)
types = np.array([int(t[4:]) for t in cells['cell_type']])
sample = cells['sample']
ids = cells['cell_id']

# pick a query cell in the middle of tissue2 and search the other tissues with the command line tool
q_sample = 'tissue2'
in_q = np.flatnonzero(sample == q_sample)
mid = np.array([x[in_q].mean(), y[in_q].mean()])
q = in_q[np.argmin((x[in_q] - mid[0]) ** 2 + (y[in_q] - mid[1]) ** 2)]
qfile = os.path.join(OUT, '_query.txt')
open(qfile, 'w').write(ids[q] + '\n')
res_file = os.path.join(OUT, '_neighbors.csv')
subprocess.run([sys.executable, '-m', 'sketchsearch.cli', DATA, '--method', 'lsh', '--query-ids', qfile,
                '-o', res_file], check=True, cwd=os.path.dirname(HERE), stdout=subprocess.DEVNULL)
res = read(res_file)
os.remove(qfile)
os.remove(res_file)

# 25 nearest cells of the query, like the profile uses
same = np.flatnonzero(sample == q_sample)
d = (x[same] - x[q]) ** 2 + (y[same] - y[q]) ** 2
nbr = same[np.argsort(d)[1:26]]
profile = np.bincount(types[nbr], minlength=10) / 25

sys.path.insert(0, os.path.dirname(HERE))
from sketchsearch.cli import load_modules
shared, tissues, minhash, lsh, comparison = load_modules()
hp = minhash.make_hash_parameters(10, 128, 42)
sig = minhash.weighted_minhash(profile.reshape(1, -1), hp, 64)[0]
winner = sig // 2 ** 32

# the other tissue with the most matches
hits = res['neighbor_id']
hit_samples = res['neighbor_sample']
others = [h for h in hit_samples if h != q_sample]
show = max(set(others), key=others.count)
r = np.sqrt(d[np.argsort(d)[25]])

plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})
fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), dpi=150, gridspec_kw={'wspace': 0.32})


def tissue_panel(ax, rows, alpha):
    ax.scatter(x[rows], y[rows], c=[COLORS[t] for t in types[rows]], s=4, linewidths=0, alpha=alpha)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color('0.8')


def title(ax, letter, text):
    ax.set_title(r'$\bf{' + letter + '}$   ' + text, loc='left')


# a. one cell and its 25 nearest neighbors
ax = axes[0]
tissue_panel(ax, same, 1)
ax.add_patch(Circle((x[q], y[q]), r * 1.05, fill=False, lw=1.8, color='black'))
ax.scatter([x[q]], [y[q]], marker='*', s=140, c='black', zorder=3)
title(ax, 'a', 'One neighborhood')

# b. its profile
ax = axes[1]
ax.bar(range(10), profile, color=COLORS, width=0.75)
ax.set_xticks(range(10))
ax.set_xlabel('cell type')
ax.set_ylabel('fraction of 25 neighbors')
ax.spines[['top', 'right']].set_visible(False)
ax.set_box_aspect(1)
title(ax, 'b', 'Its profile')

# c. the MinHash signature split into 8 bands for LSH
ax = axes[2]
for k in range(64):
    band, pos = divmod(k, 8)
    ax.add_patch(Rectangle((pos + 0.06, 7 - band + 0.06), 0.88, 0.88, color=COLORS[int(winner[k])]))
ax.set_xlim(0, 8)
ax.set_ylim(0, 8)
ax.set_aspect('equal')
ax.set_xticks([])
ax.set_yticks([7.5 - b for b in range(8)])
ax.set_yticklabels(['band %d' % (b + 1) for b in range(8)], fontsize=8)
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
title(ax, 'c', 'MinHash signature')

# d. the most similar neighborhoods in another tissue
ax = axes[3]
rows = np.flatnonzero(sample == show)
tissue_panel(ax, rows, 0.35)
pos_of = {v: i for i, v in enumerate(ids)}
for h, hs in zip(hits, hit_samples):
    if hs == show:
        i = pos_of[h]
        ax.add_patch(Circle((x[i], y[i]), r * 1.05, fill=False, lw=1.5, color='black'))
        ax.scatter([x[i]], [y[i]], marker='*', s=80, c='black', zorder=3)
title(ax, 'd', 'Matches in ' + show)

fig.savefig(os.path.join(OUT, 'overview.png'), bbox_inches='tight', pad_inches=0.1)
plt.close(fig)
print('saved', os.path.join(OUT, 'logo.png'), 'and', os.path.join(OUT, 'overview.png'))
