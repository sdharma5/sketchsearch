"""Command-line version of the colorectal_cancer tutorial (the CODEX numbers in Table 2 of the report).
Run from the top of the repository:
    python reproduce/codex_colorectal_cancer.py
It reads the data shipped in reproduce/data/ and needs no internet. Without that copy, it downloads
the data into codex_data/ the first time, and later runs read the saved download.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import os
import re
import subprocess
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.titlesize': 10.5, 'axes.titlelocation': 'left',
                     'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

URL = ('https://raw.githubusercontent.com/nolanlab/TissueSchematics/'
       '84fcc8cfd519d99ec6acf6bf94549bc4a5a14e3d/ipynb/windows_and_SCs_spotsover750cells.csv')
SHIPPED = os.path.dirname(os.path.abspath(__file__)) + '/data/schurch2020_crc_cells.csv.gz'  # in the repository
RAW = 'codex_data/windows_and_SCs_spotsover750cells.csv'     # a saved download, used if there is no shipped copy
os.makedirs('codex_data', exist_ok=True)
source = SHIPPED
if not os.path.exists(SHIPPED):
    source = RAW
    if not os.path.exists(RAW):
        data = urllib.request.urlopen(URL).read()
        with open(RAW + '.part', 'wb') as f:      # renamed only when complete, so a cut download is not reused
            f.write(data)
        os.replace(RAW + '.part', RAW)
columns = {'spots': 'sample', 'patients': 'patient', 'groups': 'group', 'X:X': 'x', 'Y:Y': 'y',
           'ClusterName': 'cell_type', 'neighborhood10': 'neighborhood'}
raw = pd.read_csv(source, usecols=list(columns))     # the shipped copy has only these 7 columns

cells = raw.rename(columns=columns)
cells = cells[cells['cell_type'] != 'dirt']
cells['neighborhood'] = 'CN ' + cells['neighborhood'].astype(str)
cells = cells.sample(frac=1, random_state=0).reset_index(drop=True)     # random row order, see below
cells.insert(0, 'cell_id', np.arange(len(cells)))

CELLS = 'codex_data/crc_cells.csv'
cells.to_csv(CELLS, index=False)
cells.head()

print(len(cells), 'cells,', cells['cell_type'].nunique(), 'cell types,', cells['sample'].nunique(), 'spots,',
      cells['patient'].nunique(), 'patients')
cells.groupby('sample').size().describe().round(0)

overall = cells['cell_type'].value_counts(normalize=True)
common = overall[overall >= 0.01].index
share = pd.crosstab(cells['neighborhood'], cells['cell_type'], normalize='index')[common]
enrichment = share / overall[common]
CN_NAMES = sorted(cells['neighborhood'].unique(), key=lambda s: int(s.split()[1]))
top = {cn: ', '.join(enrichment.loc[cn].sort_values(ascending=False).index[:2]) for cn in CN_NAMES}
pd.DataFrame({'cells': cells['neighborhood'].value_counts().reindex(CN_NAMES),
              'most enriched cell types': pd.Series(top)})

def tissue_map(ax, part, column, names, colors, title, size=1.5):
    for name, color in zip(names, colors):
        sel = part[part[column] == name]
        ax.scatter(sel['x'], sel['y'], s=size, color=color, label=name, linewidths=0, rasterized=True)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color('0.8')
    ax.set_title(title)

SPOT = '2_B'     # the largest of the three spots of patient 1
spot = cells[cells['sample'] == SPOT]
main_types = cells['cell_type'].value_counts().index[:8].tolist()
spot = spot.assign(type_shown=np.where(spot['cell_type'].isin(main_types), spot['cell_type'], 'other'))
type_colors = list(plt.cm.tab10.colors[:8]) + [(0.82, 0.82, 0.82)]
cn_colors = list(plt.cm.tab10.colors)

fig, ax = plt.subplots(1, 2, figsize=(10, 5.6))
tissue_map(ax[0], spot, 'type_shown', main_types + ['other'], type_colors, 'Cell type (8 most common)', size=5)
tissue_map(ax[1], spot, 'neighborhood', CN_NAMES, cn_colors, 'Cellular neighborhood (Schürch et al.)', size=5)
for a, n in zip(ax, [2, 5]):
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=n, fontsize=8, markerscale=2.5,
             handletextpad=0.2, columnspacing=0.8)
fig.tight_layout()

patient_spots = sorted(cells.loc[cells['patient'] == 1, 'sample'].unique())
queries = cells[cells['patient'] == 1].sample(1000, random_state=0)
with open('codex_data/crc_queries.txt', 'w') as f:
    f.write('\n'.join(queries['cell_id'].astype(str)))
print('patient 1 spots:', ' '.join(patient_spots))

import subprocess, shlex; subprocess.run([sys.executable, "-m", "sketchsearch.cli"] + shlex.split("codex_data/crc_cells.csv --query-samples 1_A 2_A 2_B --query-ids codex_data/crc_queries.txt -o codex_data/crc_exact.csv"), check=True)

def agreement(res, label, min_queries=1):
    # fraction of each query's matches that carry the same label as the query
    res = res.copy()
    res['query_label'] = label.loc[res['query_id']].values
    res['match_label'] = label.loc[res['neighbor_id']].values
    res['same'] = res['query_label'] == res['match_label']
    per_query = res.groupby(['query_id', 'query_label'])['same'].mean().reset_index()
    table = per_query.groupby('query_label')['same'].agg(['mean', 'size'])
    table.columns = ['agreement', 'queries']
    return res, table[table['queries'] >= min_queries]

def chance(searched, label, names):
    # agreement expected if the 10 matches were drawn at random from the searched cells
    share = label.loc[searched].value_counts(normalize=True)
    return share.reindex(names).fillna(0)

def agreement_plot(ax, table, base, color, title):
    y = np.arange(len(table))
    ax.barh(y, table['agreement'], height=0.6, color=color, label='sketchsearch matches')
    ax.scatter(base.loc[table.index], y, marker='|', s=180, color='0.15', linewidths=2, zorder=3,
               label='random cells (chance)')
    for yy, v in zip(y, table['agreement']):
        ax.text(v + 0.015, yy, f'{v:.2f}', va='center', fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{name}  (n = {n})' for name, n in zip(table.index, table['queries'])])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel('Agreement (fraction of matches with the same label)')
    ax.invert_yaxis()
    ax.set_title(title)
    height = ax.get_position().height * ax.figure.get_figheight()
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.7 / height), ncol=2, fontsize=8.5, handletextpad=0.4)

res = pd.read_csv('codex_data/crc_exact.csv')
label = cells.set_index('cell_id')['neighborhood']
searched = cells.loc[cells['patient'] != 1, 'cell_id']
res, table = agreement(res, label, min_queries=20)
table = table.reindex([cn for cn in CN_NAMES if cn in table.index])
base = chance(searched, label, CN_NAMES)

fig, ax = plt.subplots(figsize=(8, 3.6))
agreement_plot(ax, table, base, '#3366cc', 'Matches from other patients, by CN of the query')
fig.tight_layout()

print('overall agreement:', round(res['same'].mean(), 3))

shown = list(table.index)
confusion = pd.crosstab(res['query_label'], res['match_label'], normalize='index').reindex(index=shown, columns=CN_NAMES).fillna(0)

fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(shown) + 1.3))
im = ax.imshow(confusion.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
for i in range(confusion.shape[0]):
    for j in range(confusion.shape[1]):
        v = confusion.iat[i, j]
        ax.text(j, i, f'{v:.2f}'.lstrip('0') if v >= 0.005 else '', ha='center', va='center', fontsize=8,
                color='white' if v > 0.55 else '0.15')
ax.set_xticks(range(len(CN_NAMES)))
ax.set_xticklabels([c.replace('CN ', '') for c in CN_NAMES])
ax.set_yticks(range(len(shown)))
ax.set_yticklabels(shown)
ax.set_xlabel('CN of the match')
ax.set_ylabel('CN of the query')
for side in ax.spines.values():
    side.set_visible(False)
bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 0.5, 1])
bar.set_label('Fraction of matches')
fig.tight_layout()

def search(method, *extra):
    # run sketchsearch and read the build and query times from what it prints
    out_file = OUT + '_' + method + '.csv'
    cmd = [sys.executable, '-m', 'sketchsearch.cli', CELLS, '--method', method, '-o', out_file] + QUERY_ARGS + list(extra)
    text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    build = float(re.search(r'build took ([\d.]+) s', text).group(1))
    median = float(re.search(r'median query ([\d.]+) ms', text).group(1))
    return pd.read_csv(out_file), build, median

def recall(res, exact):
    # a match counts as correct if its exact score is at least the 10th best exact score for that query
    tenth = exact.groupby('query_id')['score'].min()
    r = res.merge(tenth.rename('tenth'), left_on='query_id', right_index=True)
    good = (r['score'] >= r['tenth'] - 1e-12).groupby(r['query_id']).sum().reindex(tenth.index, fill_value=0)
    return float((good.clip(upper=10) / 10).mean())

COLORS = {'exact': '0.45', 'kdtree': '#1b9e77', 'lsh': '#3366cc', 'kmeans': '#d95f02'}
OUT = 'codex_data/crc'
QUERY_ARGS = ['--query-samples'] + patient_spots + ['--query-ids', 'codex_data/crc_queries.txt']

results = {m: search(m) for m in ['exact', 'kdtree', 'lsh']}
exact = results['exact'][0]
table = pd.DataFrame([{'method': m, 'median query (ms)': t, 'build (s)': b, 'recall': recall(r, exact),
                       'CN agreement': agreement(r, label)[0]['same'].mean()}
                      for m, (r, b, t) in results.items()])
print(table.round(3))

fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.2), sharey=True, gridspec_kw={'wspace': 0.08})
y = np.arange(len(table))
colors = [COLORS[m] for m in table['method']]
ax[0].barh(y, table['median query (ms)'], color=colors, height=0.6)
ax[1].barh(y, table['recall'], color=colors, height=0.6)
top = table['median query (ms)'].max()
for yy, v in zip(y, table['median query (ms)']):
    ax[0].text(v + top * 0.02, yy, f'{v:.2g} ms' if v < 10 else f'{v:.0f} ms', va='center', fontsize=9)
for yy, v in zip(y, table['recall']):
    ax[1].text(v + 0.015, yy, f'{v:.2f}', va='center', fontsize=9)
ax[0].set_yticks(y)
ax[0].set_yticklabels(table['method'])
ax[0].set_xlim(0, top * 1.25)
ax[0].set_xlabel('Median time per query (ms)')
ax[1].set_xlim(0, 1.12)
ax[1].set_xticks([0, 0.25, 0.5, 0.75, 1])
ax[1].set_xlabel('Recall of the exact top 10')
ax[0].invert_yaxis()
ax[0].set_title('Query time (lower is faster)')
ax[1].set_title('Recall (higher is better)')
fig.tight_layout()
