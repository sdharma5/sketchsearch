"""Command-line version of the mouse_spleen tutorial (the CODEX numbers in Table 2 of the report).
Run from the top of the repository:
    python reproduce/codex_mouse_spleen.py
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
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.titlesize': 10.5, 'axes.titlelocation': 'left',
                     'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

URL = ('https://raw.githubusercontent.com/huBioinfo/CytoCommunity/'
       '13bd3e69a161b787b04fdf5c75c9d1c764e9cb90/CODEX_SpleenDataset.zip')
SHIPPED = os.path.dirname(os.path.abspath(__file__)) + '/data/CODEX_SpleenDataset.zip'  # in the repository
RAW = 'codex_data/CODEX_SpleenDataset.zip'     # a saved download, used if there is no shipped copy
os.makedirs('codex_data', exist_ok=True)
source = SHIPPED
if not os.path.exists(SHIPPED):
    source = RAW
    if not os.path.exists(RAW):
        data = urllib.request.urlopen(URL).read()
        with open(RAW + '.part', 'wb') as f:      # renamed only when complete, so a cut download is not reused
            f.write(data)
        os.replace(RAW + '.part', RAW)
archive = zipfile.ZipFile(source)

parts = []
for name in sorted(archive.namelist()):
    if name.endswith('.csv') and not name.startswith('__MACOSX'):
        part = pd.read_csv(archive.open(name))
        part.insert(0, 'sample', os.path.basename(name)[:-4])     # BALBc-1, BALBc-2, BALBc-3
        parts.append(part)

cells = pd.concat(parts, ignore_index=True)
cells = cells.rename(columns={'x_coordinate': 'x', 'y_coordinate': 'y',
                              'CellType': 'cell_type', 'Compartment': 'compartment'})
cells = cells.sample(frac=1, random_state=0).reset_index(drop=True)     # random row order, see below
cells.insert(0, 'cell_id', np.arange(len(cells)))

CELLS = 'codex_data/spleen_cells.csv'
cells.to_csv(CELLS, index=False)
cells.head()

print(len(cells), 'cells,', cells['cell_type'].nunique(), 'cell types')
pd.crosstab(cells['sample'], cells['compartment'], margins=True, margins_name='total')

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

spleen = cells[cells['sample'] == 'BALBc-1']
main_types = cells['cell_type'].value_counts().index[:8].tolist()
spleen = spleen.assign(type_shown=np.where(spleen['cell_type'].isin(main_types), spleen['cell_type'], 'other'))
type_colors = list(plt.cm.tab10.colors[:8]) + [(0.82, 0.82, 0.82)]
compartments = ['red pulp', 'PALS', 'marginal zone', 'B-zone']
comp_colors = ['#d95f02', '#1b9e77', '#7570b3', '#e7298a']

fig, ax = plt.subplots(1, 2, figsize=(10, 5.6))
tissue_map(ax[0], spleen, 'type_shown', main_types + ['other'], type_colors, 'Cell type (8 most common)')
tissue_map(ax[1], spleen, 'compartment', compartments, comp_colors, 'Annotated compartment')
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, markerscale=5,
             handletextpad=0.2, columnspacing=0.8)
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, markerscale=5,
             handletextpad=0.2, columnspacing=0.8)
fig.tight_layout()

queries = cells[(cells['sample'] == 'BALBc-1') & (cells['compartment'] != 'NoAnnotation')]
queries = queries.sample(1000, random_state=0)
with open('codex_data/spleen_queries.txt', 'w') as f:
    f.write('\n'.join(queries['cell_id'].astype(str)))

import subprocess, shlex; subprocess.run([sys.executable, "-m", "sketchsearch.cli"] + shlex.split("codex_data/spleen_cells.csv --query-samples BALBc-1 --query-ids codex_data/spleen_queries.txt -o codex_data/spleen_exact.csv"), check=True)

res = pd.read_csv('codex_data/spleen_exact.csv')
res.head()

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

label = cells.set_index('cell_id')['compartment']
searched = cells.loc[cells['sample'] != 'BALBc-1', 'cell_id']
res, table = agreement(res, label)
table = table.reindex(compartments)
base = chance(searched, label, compartments)

fig, ax = plt.subplots(figsize=(8, 2.8))
agreement_plot(ax, table, base, '#3366cc', 'Matches from other spleens, by compartment of the query')
fig.tight_layout()

print('overall agreement:', round(res['same'].mean(), 3))

other = cells[cells['sample'] == 'BALBc-2']
xy = cells.set_index('cell_id')[['x', 'y']]
fig, ax = plt.subplots(1, 2, figsize=(10, 5.4))
for a, comp, light, dark in zip(ax, ['PALS', 'B-zone'], ['#bfe3d6', '#f6c6df'], ['#0b6e4f', '#b0126a']):
    inside = other['compartment'] == comp
    a.scatter(other.loc[~inside, 'x'], other.loc[~inside, 'y'], s=1, color='0.9', linewidths=0,
              rasterized=True, label='other compartments')
    a.scatter(other.loc[inside, 'x'], other.loc[inside, 'y'], s=1, color=light, linewidths=0,
              rasterized=True, label=comp + ' in BALBc-2')
    hits = res[(res['query_label'] == comp) & (res['neighbor_sample'] == 'BALBc-2')]
    a.scatter(xy.loc[hits['neighbor_id'], 'x'], xy.loc[hits['neighbor_id'], 'y'], s=4, color=dark,
              linewidths=0, label='matches of ' + comp + ' queries (' + str(len(hits)) + ')')
    a.set_aspect('equal')
    a.set_xticks([])
    a.set_yticks([])
    for side in a.spines.values():
        side.set_visible(True)
        side.set_color('0.8')
    a.set_title(comp + ' queries: matches in BALBc-2')
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, markerscale=4,
             handletextpad=0.2, columnspacing=0.8)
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
OUT = 'codex_data/spleen'
QUERY_ARGS = ['--query-samples', 'BALBc-1', '--query-ids', 'codex_data/spleen_queries.txt']

results = {m: search(m) for m in ['exact', 'kdtree', 'lsh', 'kmeans']}
exact = results['exact'][0]
table = pd.DataFrame([{'method': m, 'median query (ms)': t, 'build (s)': b, 'recall': recall(r, exact),
                       'compartment agreement': agreement(r, label)[0]['same'].mean()}
                      for m, (r, b, t) in results.items()])
print(table.round(3))

fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.6), sharey=True, gridspec_kw={'wspace': 0.08})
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
