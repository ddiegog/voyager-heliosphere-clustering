# Voyager Heliosphere 2 Clustering

Unsupervised identification of heliospheric regions from Voyager 2 magnetic field and plasma data.

> Status: Phase 0 (project setup). Work in progress.

## Overview

This project uses hourly magnetic field and plasma measurements from the Voyager 2 spacecraft to identify distinct regions of the heliosphere (for example the supersonic solar wind, the heliosheath beyond the termination shock, and the interstellar medium beyond the heliopause) using clustering algorithms (K-Means, Gaussian Mixture Models, DBSCAN). Linear and logistic regression are used to study relationships between physical variables and to classify regions.

_TODO: one-paragraph summary of the main findings._

## Scientific background

_TODO: short explanation of the heliosphere, the solar wind, the termination shock (crossed by Voyager 2 in 2007) and the heliopause (crossed in 2018), and why these regions should differ in magnetic field strength, plasma density, temperature and speed._

## Data

- **Source:** NASA Space Physics Data Facility (SPDF), COHOWeb, Voyager 2 hourly merged magnetic field and plasma data.
- **Resolution:** 1 hour.
- **Variables (planned):** heliocentric distance, magnetic field magnitude and components, plasma speed, proton density, proton temperature.

Raw and processed data are not stored in this repository. See [How to reproduce](#how-to-reproduce).

_TODO: exact dataset name, URL, time span, fill values and known data gaps._

## Methodology

1. Data download (`src/download.py`)
2. Cleaning and handling of fill values and gaps (`src/clean.py`)
3. Exploratory data analysis (`notebooks/01_eda.ipynb`)
4. Feature engineering and scaling (`src/features.py`)
5. Clustering: K-Means, GMM, DBSCAN, with model selection (elbow, silhouette, BIC)
6. Regression: linear regression between physical variables, logistic regression to classify regions
7. Physical interpretation of the clusters

_TODO: details as each phase is completed._

## Results

_TODO: key figures (saved in `reports/figures/`) and interpretation._

## How to reproduce

Requires Python 3.11 or newer.

```bash
git clone https://github.com/<your-username>/voyager-heliosphere-clustering.git
cd voyager-heliosphere-clustering

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

_TODO: commands to download and process the data (Phase 1 onwards)._

## Project structure

```
voyager-heliosphere-clustering/
├── data/
│   ├── raw/            # Downloaded data (not committed)
│   └── processed/      # Cleaned data (not committed)
├── notebooks/          # EDA and experiments (01_eda.ipynb, ...)
├── reports/
│   └── figures/        # Plots for the README and the article
├── src/
│   ├── download.py     # Data download
│   ├── clean.py        # Data cleaning
│   └── features.py     # Feature engineering
├── requirements.txt
└── README.md
```

## References

- NASA SPDF COHOWeb: https://omniweb.gsfc.nasa.gov/coho/
- Richardson, J. D. et al. (2019). Voyager 2 plasma observations of the heliopause and interstellar medium. *Nature Astronomy*, 3, 1019–1023.
- Burlaga, L. F. et al. (2019). Magnetic field and particle measurements made by Voyager 2 at and near the heliopause. *Nature Astronomy*, 3, 1007–1012.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
