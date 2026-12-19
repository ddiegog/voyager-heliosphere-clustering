# Voyager Heliosphere 2 Clustering

Unsupervised identification of heliospheric regions from Voyager 2 magnetic field and plasma data.

> Status: Phase 0 (project setup). Work in progress.

## Overview

This project uses hourly magnetic field and plasma measurements from the Voyager 2 spacecraft to identify distinct regions of the heliosphere (for example the supersonic solar wind, the heliosheath beyond the termination shock, and the interstellar medium beyond the heliopause) using clustering algorithms (K-Means, Gaussian Mixture Models, DBSCAN). Linear and logistic regression are used to study relationships between physical variables and to classify regions.

_TODO: one-paragraph summary of the main findings._

## Scientific background

The Sun continuously emits the **solar wind**, a stream of ionized gas (mostly protons and electrons) that flows outward at roughly 400 km/s and carries the Sun's magnetic field with it. As the solar wind expands into space, it carves out a huge bubble in the surrounding interstellar gas. This bubble is called the **heliosphere**. Voyager 2, launched in 1977, is one of only two spacecraft that have crossed its boundaries, and it is the only one with a working plasma instrument there. That makes its data unique for studying the outer heliosphere.

Moving outward from the Sun, Voyager 2 passed through three physically distinct regions:

1. **Supersonic solar wind** (inside about 84 AU). The wind travels faster than the local speed of sound and the magnetic field gets weaker with distance from the Sun. As the plasma expands, it becomes less dense and cools. Here the plasma is fast, very tenuous and has a weak field.
2. **Heliosheath** (about 84 to 119 AU). At the **termination shock**, the solar wind suddenly drops below the speed of sound as it starts to feel the pressure of the interstellar medium. Voyager 2 crossed the shock several times between 30 August and 1 September 2007, at 83.7 AU (Richardson et al., 2008). Beyond the shock the plasma is slower (the bulk speed dropped from about 400 to about 300 km/s), denser and hotter, and the magnetic field is compressed and more turbulent. The plasma was 5 to 10 times cooler than predicted, because much of the energy went into "pickup ions" that Voyager's plasma instrument does not measure.
3. **Very local interstellar medium (VLISM)** (beyond about 119 AU). Voyager 2 crossed the **heliopause**, the boundary between solar and interstellar plasma, on 5 November 2018 at 119 AU (Richardson et al., 2019). Before it, a boundary layer about 1.5 AU wide was seen, where the plasma slowed, heated up and was twice as dense as typical heliosheath plasma. Beyond the heliopause the plasma is about 20 times denser than in the heliosphere (Gurnett & Kurth, 2019) and much colder. The solar wind outflow essentially stops there, and the magnetic field is stronger and smoother (Burlaga et al., 2019).

**Why clustering should work.** Each region has its own combination of bulk speed, density, temperature and magnetic field strength and variability. Hourly measurements from each region should therefore form separate groups in feature space. Because the crossing dates are known, they give an independent ground truth. We can check whether unsupervised methods (K-Means, GMM, DBSCAN) find the physical boundaries without ever being told where they are. We can also use those dates as labels for a logistic-regression classifier.

**Caveats.** The boundaries are not perfectly sharp. The heliosheath, for example, has internal structure, and the solar cycle changes the solar wind over time. Heliocentric distance alone would trivially separate the regions, so it should be left out of the clustering features (or used only for validation) to keep the problem honest.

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
git clone https://github.com/ddiegog/voyager-heliosphere-clustering.git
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
- Richardson, J. D. et al. (2008). Cool heliosheath plasma and deceleration of the upstream solar wind at the termination shock. *Nature*, 454, 63–66.
- Gurnett, D. A. & Kurth, W. S. (2019). Plasma densities near and beyond the heliopause from the Voyager 1 and 2 plasma wave instruments. *Nature Astronomy*, 3, 1024–1028.
- Richardson, J. D. et al. (2019). Voyager 2 plasma observations of the heliopause and interstellar medium. *Nature Astronomy*, 3, 1019–1023.
- Burlaga, L. F. et al. (2019). Magnetic field and particle measurements made by Voyager 2 at and near the heliopause. *Nature Astronomy*, 3, 1007–1012.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
