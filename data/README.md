# Data

We don't commit any raw or processed data to this repo — PaySim is a few hundred
MB as a CSV, and there's no good reason to bloat git history with it when it's a
one-command download.

## Getting the data

1. Make sure we have a Kaggle account and an API token set up
   (`~/.kaggle/kaggle.json` — **never commit this file**, it's already covered by
   `.gitignore`).
2. Run:

```bash
python scripts/download_data.py
```

This pulls the PaySim dataset (`ealaxi/paysim1` on Kaggle) into `data/raw/`.

## Folder layout

- `data/raw/` — the untouched PaySim CSV, exactly as downloaded. Gitignored.
- `data/processed/` — engineered feature tables produced by the notebooks in
  `notebooks/02_feature_engineering.ipynb` and
  `notebooks/03_graph_features.ipynb`. Also gitignored — these are regenerated
  by running the notebooks/scripts, not stored.

## Provenance note

PaySim (Lopez-Rojas, Elmir & Axelsson, 2016) is a **synthetic** dataset —
simulated mobile money transactions modeled on aggregated real transaction logs
from an African mobile money provider, not raw transactions from a real bank. It's
~6.3M rows, fraud is ~0.13% of the data, and fraud only ever shows up in
`TRANSFER` and `CASH_OUT` transaction types. We rely on this fact directly in our
EDA and feature engineering — worth remembering if this repo gets revisited months
later and the "why only these two types" reasoning isn't obvious anymore.