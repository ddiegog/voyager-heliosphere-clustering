# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Phases 0 (setup), 1 (getting the data), 2 (cleaning), 3 (EDA), 4 (feature preparation), 5 (clustering), 5b (scaling check) and 5c (final map) are done; see the progress table in README.md.

- `src/download.py` fetches the raw files into `data/raw/`.
- `src/clean.py` (`python -m src.clean [--min-hours N]`, default 6) writes `data/processed/voyager2_daily.parquet`. Its `region` column is for validation only, never a model feature.
- `notebooks/01_raw_inspection.ipynb` holds the evidence behind the cleaning rules; `notebooks/02_cleaning_check.ipynb` checks the cleaned output; `notebooks/03_eda.ipynb` is the exploratory analysis.
- `docs/experiments.md` defines the features of clustering Experiments A and B.
- `src/features.py` defines the experiment variants (`VARIANTS`) and `build_matrix(variant, scaler="standard", exclude_planets=True)`; `notebooks/04_features.ipynb` checks them and explains the scaler choice. `python -m src.features` prints the size of each variant.
- `src/clustering.py` fits K-Means, GMM and DBSCAN and evaluates them; `notebooks/05_clustering.ipynb` compares them on `A_core` and `B_core` with `scaler="robust"` (the `build_matrix` default is still `"standard"`).
- `notebooks/05b_scaling.ipynb` compares scalers (`"robust"`, `"standard"`, `"robust_clip"`, `"quantile"`), the `B_core_dir` variant and `build_matrix(..., min_dist_au=15)`, using `run_protocol` from `src/clustering.py`; `src/plotting.py` holds the cluster and region colours.
- `notebooks/05c_final_map.ipynb` builds the final map with `src/final_map.py` (A: `A_core`, standard scaler, K-Means k=2; B: `B_core_dir`, robust scaler, 15 AU or more, K-Means k=3) and writes the `reports/figures/results_*.png` figures used in the README.

There are no tests, linter or build configuration yet.

## Setup

Python 3.11+. Dependencies are pinned in `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, seaborn, requests, jupyter).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Planned pipeline (see README.md)

Data flows one way through `src/`, with notebooks consuming the outputs:

1. `download.py` — fetch Voyager 2 hourly merged magnetic field + plasma data from NASA SPDF COHOWeb into `data/raw/` (original files, untouched).
2. `clean.py` — parse raw files, build timestamps, replace fill values (e.g. 999.9) with NaN, handle gaps/outliers, write tidy data to `data/processed/`.
3. `features.py` — derive features (field magnitude, plasma beta, log density/temperature, rolling stats) and scaled matrices for K-Means, GMM, DBSCAN and the regression models.
4. Notebooks in `notebooks/` (e.g. `01_eda.ipynb`) do EDA, clustering with model selection (elbow, silhouette, BIC), and regression; figures go in `reports/figures/`.

The scientific goal is to recover heliospheric regions (supersonic solar wind, heliosheath past the termination shock crossed in 2007, interstellar medium past the heliopause crossed in 2018) without labels. Those crossing dates can serve as ground truth for validating clusters and as labels for the logistic-regression classifier.

## Conventions

- `data/raw/` and `data/processed/` contents are gitignored (only `.gitkeep` is tracked); never commit data. Reproducibility relies on the download script, not stored files.
- Reusable code goes in the `src/` package; notebooks should import from it rather than duplicate logic.
