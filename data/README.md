# NSL-KDD dataset

This directory holds the NSL-KDD network-intrusion dataset used to train and
evaluate the API's model.

| File | Rows | Purpose |
| --- | --- | --- |
| `KDDTrain+.txt` | 125,973 | training split |
| `KDDTest+.txt` | 22,544 | held-out test split |

The files are headerless CSVs with 43 columns: the 41 NSL-KDD features, then
`class` (fine-grained attack name) and `difficulty`. `src/preprocess.py`
provides the canonical column names and maps the raw attack names onto the five
API labels (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`).

Both files are git-ignored. Fetch them with:

```powershell
.\.venv\Scripts\python.exe data\download_data.py
```

The script skips non-empty local files, validates the expected row counts and
accepts `--force` to re-download. Source:
<https://github.com/defcom17/NSL_KDD>.
