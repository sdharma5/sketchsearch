# CODEX data shipped with the code

These two files let `reproduce/codex_mouse_spleen.py` and `reproduce/codex_colorectal_cancer.py` (Table 2 of the report) run without internet. They are copies of published data, included only so the results can be reproduced. The data belongs to the original authors: cite their papers if you use it.

| file | size | what it is | source |
|---|---|---|---|
| `CODEX_SpleenDataset.zip` | 1.4 MB | the file as downloaded, unchanged: three BALB/c spleens, one csv each | Goltsev, Y. et al. (2018). Deep profiling of mouse splenic architecture with CODEX multiplexed imaging. *Cell*, 174(4), 968-981. Copy from [CytoCommunity](https://github.com/huBioinfo/CytoCommunity) (Hu et al., 2024; MIT license), commit `13bd3e69a161b787b04fdf5c75c9d1c764e9cb90`, `CODEX_SpleenDataset.zip` |
| `schurch2020_crc_cells.csv.gz` | 1.4 MB | the 7 columns the script uses (`spots`, `patients`, `groups`, `X:X`, `Y:Y`, `ClusterName`, `neighborhood10`) of the published table, with every row, compressed with gzip. Nothing else is changed | Schürch, C. M. et al. (2020). Coordinated cellular neighborhoods orchestrate antitumoral immunity at the colorectal cancer invasive front. *Cell*, 182(5), 1341-1359. Copy from [TissueSchematics](https://github.com/nolanlab/TissueSchematics) (Bhate et al., 2022), commit `84fcc8cfd519d99ec6acf6bf94549bc4a5a14e3d`, `ipynb/windows_and_SCs_spotsover750cells.csv` (67 MB, 254,117 rows). That repository states no license |

The trimmed colorectal file reads back exactly as the same 7 columns of the full file: the same 254,117 rows, values and column types. If either file is missing here, the script downloads the original from the pinned commit above into `codex_data/` and reuses that download on later runs.
