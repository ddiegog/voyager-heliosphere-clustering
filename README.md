# Voyager Heliosphere 2 Clustering

Unsupervised identification of heliospheric regions from Voyager 2 magnetic field and plasma data.

<p align="center">
  <img src="reports/figures/header_voyager_heliosphere.jpg" alt="Illustration of the heliosphere with Voyager 1 and Voyager 2 beyond the heliopause" width="800">
  <br>
  <sub>Voyager 1 and Voyager 2 outside the heliosphere. Image: <a href="https://images.nasa.gov/details/PIA22835">PIA22835, NASA/JPL-Caltech</a>.</sub>
</p>

**Read the article:** [Voyager 2 Crossed Two Invisible Borders. I Asked K-Means to Find Them](https://medium.com/@guerradiego2020/voyager-2-crossed-two-invisible-borders-i-asked-k-means-to-find-them-08ed239e1d45) (Medium). It tells the story behind this project: what I tried, what didn't work and what I learned.

> Status: Phases 0 (project setup), 1 (getting the data), 2 (cleaning), 3 (exploratory data analysis), 4 (features and scaling), 5 (clustering), 5b (scaling check) and 5c (final map) complete. See [Methodology](#methodology) for the full roadmap.

## Table of contents

- [Overview](#overview)
- [Scientific background](#scientific-background)
- [Data](#data)
- [Methodology](#methodology)
   - [Phase 0. Project setup](#phase-0-project-setup)
   - [Phase 1. Getting the data](#phase-1-getting-the-data)
   - [Phase 2. Cleaning](#phase-2-cleaning)
   - [Phase 3. Exploratory data analysis](#phase-3-exploratory-data-analysis)
   - [Phase 4. Features and scaling](#phase-4-features-and-scaling)
   - [Phase 5. Clustering (the core of the project)](#phase-5-clustering-the-core-of-the-project)
- [Results](#results)
- [Next steps](#next-steps-not-addressed-in-this-project)
- [How to reproduce](#how-to-reproduce)
- [Project structure](#project-structure)
- [Author](#author)
- [References](#references)

## Overview

This project uses hourly magnetic field and plasma measurements from the Voyager 2 spacecraft to identify distinct regions of the heliosphere (for example the supersonic solar wind, the heliosheath beyond the termination shock, and the interstellar medium beyond the heliopause) using clustering algorithms (K-Means, Gaussian Mixture Models, DBSCAN).

I found that K-Means can locate the edges of the heliosphere without being given the crossing dates. The final map labels 97.6% of its labelled days correctly (ARI 0.925). The result depends heavily on choices about features, scaling and which days to include, and I made those choices with the crossing dates in view, so the scores are optimistic. See [Results](#results).

## Scientific background

The Sun continuously emits the **solar wind**, a stream of ionized gas (mostly protons and electrons) that flows outward at roughly 400 km/s and carries the Sun's magnetic field with it. As the solar wind expands into space, it carves out a huge bubble in the surrounding interstellar gas. This bubble is called the **heliosphere**. Voyager 2, launched in 1977, is one of only two spacecraft that have crossed its boundaries, and it is the only one with a working plasma instrument there. That makes its data unique for studying the outer heliosphere.

Moving outward from the Sun, Voyager 2 passed through three physically distinct regions:

1. **Supersonic solar wind** (inside about 84 AU). The wind travels faster than the local speed of sound and the magnetic field gets weaker with distance from the Sun. As the plasma expands, it becomes less dense and cools. Here the plasma is fast, very tenuous and has a weak field.
2. **Heliosheath** (about 84 to 119 AU). At the **termination shock**, the solar wind suddenly drops below the speed of sound as it starts to feel the pressure of the interstellar medium. Voyager 2 crossed the shock several times between 30 August and 1 September 2007, at 83.7 AU (Richardson et al., 2008). Beyond the shock the plasma is slower (the bulk speed dropped from about 400 to about 300 km/s), denser and hotter, and the magnetic field is compressed and more turbulent. The plasma was 5 to 10 times cooler than predicted, because much of the energy went into "pickup ions" that Voyager's plasma instrument does not measure.
3. **Very local interstellar medium (VLISM)** (beyond about 119 AU). Voyager 2 crossed the **heliopause**, the boundary between solar and interstellar plasma, on 5 November 2018 at 119 AU (Richardson et al., 2019). Before it, a boundary layer about 1.5 AU wide was seen, where the plasma slowed, heated up and was twice as dense as typical heliosheath plasma. Beyond the heliopause the plasma is about 20 times denser than in the heliosphere (Gurnett & Kurth, 2019) and much colder. The solar wind outflow essentially stops there, and the magnetic field is stronger and smoother (Burlaga et al., 2019).

**Why clustering should work.** Each region has its own combination of bulk speed, density, temperature and magnetic field strength and variability. Hourly measurements from each region should therefore form separate groups in feature space. Because the crossing dates are known, they give an independent ground truth. This makes it possible to check whether unsupervised methods (K-Means, GMM, DBSCAN) find the physical boundaries without ever being told where they are.

**Caveats.** The boundaries are not perfectly sharp. The heliosheath, for example, has internal structure, and the solar cycle changes the solar wind over time. Heliocentric distance alone would trivially separate the regions, so it should be left out of the clustering features (or used only for validation) to keep the problem honest.

## Data

- **Source:** NASA Space Physics Data Facility (SPDF), COHOWeb, Voyager 2 hourly merged magnetic field, plasma and particle data.
- **Files:** `vy2_1977.asc` to `vy2_2024.asc`, with the column description in `vy2mgd.txt`, from <https://spdf.gsfc.nasa.gov/pub/data/voyager/voyager2/merged> (about 130 MB).
- **Resolution:** 1 hour in the raw files, resampled to 1 day. A day needs at least 6 valid hours for an instrument group, otherwise it is left empty.
- **Variables in the final models** (A finds the termination shock, B all three regions):

| Variable | Model A | Model B |
|---|:-:|:-:|
| Plasma speed, two flow angles, proton temperature (log10) | yes | |
| Magnetic field strength (log10) | yes | yes |
| Magnetic field direction (tangential and normal components divided by the strength) | | yes |
| Proton fluxes at 3.0-17.3 MeV (LECP), 3.0-4.6 MeV and 344-479 MeV (CRS), all log10 | yes | yes |

- **Tested but not in the final models:** proton density and relative field fluctuation.
- **Never a feature:** heliocentric distance. It is used only to leave out days below 15 AU in model B.

Raw and processed data are not stored in this repository. See [How to reproduce](#how-to-reproduce).

**Fill values.** Missing measurements are written as a number specific to each column, replaced with NaN in [src/clean.py](src/clean.py):

| Columns | Fill value |
|---|---|
| Distance | 999.99 |
| Proton density | 99.99999 |
| Proton temperature | 9999999.0 |
| Speed, flow angles, heliographic latitude and longitude | 9999.9 |
| Field magnitude and components | 999.999 |
| Particle fluxes (LECP, CRS) | 999900.0 |

**Coverage and gaps.** Share of the days from 1977 to 2024 with data:

| Instrument | First day | Last day | Days covered | Longest gap |
|---|---|---|---|---|
| Plasma | 1977-08-24 | 2018-11-04 | 63% | 126 days (late 1988, late 1992) |
| Magnetic field | 1977-08-24 | 2024-12-30 | 80% | 196 days (June to December 2004) |
| Particles (CRS) | 1977-08-25 | 2022-03-31 | 87% | 102 days (July to October 1979) |

**No missing value reaches the algorithms.** Nothing is filled in or estimated: a day is used only if every variable of that model is present, and dropped otherwise.

| Days | Model A | Model B |
|---|---|---|
| In the model's period | 15,283 | 16,526 |
| After removing planet encounters | 15,039 | 16,282 |
| After removing days below 15 AU | not applied | 13,232 |
| **Used, with every variable present** | **9,087** | **10,150** |

A day dropped by one model can still get its label from the other. If neither can label it, it is grey in the map.

Days within 30 days of the Jupiter, Saturn, Uranus and Neptune encounters are flagged, and left out of the clustering.

## Methodology

The project is developed in phases. Each phase has a short goal and the key concepts it practices.

| Phase | Topic | Status |
|---|---|---|
| 0 | Project setup | ✅ Done |
| 1 | Getting the data | ✅ Done |
| 2 | Cleaning | ✅ Done |
| 3 | Exploratory data analysis | ✅ Done |
| 4 | Features and scaling | ✅ Done |
| 5 | Clustering | ✅ Done |
| 5b | Phase 5b – Scaling check | ✅ Done |
| 5c | Phase 5c – Final map & results | ✅ Done |

### Phase 0. Project setup

GitHub repo with `data/raw/`, `data/processed/`, `notebooks/`, `src/` and a README, plus a virtual environment and a pinned `requirements.txt`.

*Concepts:* ML project structure and reproducibility (anyone can clone the repo and get the same results).

### Phase 1. Getting the data

Download the yearly hourly files of Voyager 2 merged magnetic field and plasma data from NASA SPDF/COHOWeb (`vy2_YYYY.asc`, 1977 onwards) with a script (`src/download.py`), not by hand. Voyager 2 is used because the Voyager 1 plasma instrument stopped working in 1980. Read the column description file (`vy2mgd.txt`) before touching anything.

*Concepts:* plain-text column formats and the metadata of a scientific dataset.

### Phase 2. Cleaning

Replace fill values (such as 999.9) with NaN, build a timestamp from year, day of year and hour, and resample from hourly to daily data because of the many gaps. Density and temperature are log-transformed because they span several orders of magnitude.

*Concepts:* missing data, time series in pandas, resampling and log transforms.

### Phase 3. Exploratory data analysis

Plot each variable against time and against heliocentric distance, with histograms and correlations. Mark the known crossings with vertical lines: the termination shock (August 2007) and the heliopause (November 2018). The jumps should already be visible by eye.

*Concepts:* EDA, skewed distributions, outliers and data quality across mission epochs.

### Phase 4. Features and scaling

Choose which variables go into the models. Key decision: including heliocentric distance lets the clustering "cheat", because the regions depend on distance, so experiments are run with and without it. Then compare scalers (`StandardScaler` vs `RobustScaler`) and use PCA to visualize the data in 2D.

The feature sets of the two clustering experiments are described in [docs/experiments.md](docs/experiments.md).

*Concepts:* feature selection, normalization, PCA and explained variance.

### Phase 5. Clustering (the core of the project)

K-Means with the elbow method and silhouette score, then GMM with BIC, then DBSCAN. To validate, compare the clusters with the real regions defined by the crossing dates, using the Adjusted Rand Index and a contingency table.

The models are in `src/clustering.py`, and the comparison and its conclusions in [notebooks/05_clustering.ipynb](notebooks/05_clustering.ipynb).

*Concepts:* distance-based, probabilistic and density-based clustering; evaluation without labels and with external labels.

## Results

### Clustering: can ML find the edges of the heliosphere without labels?

**Yes, mostly: the final models find all three regions, but I needed the crossing dates to decide how to set them up.**

I compared three algorithms (K-Means, GMM and DBSCAN) on the same data. **The final map uses only K-Means**; the results of the three are not mixed. What it combines is two K-Means models trained on different variables ([notebooks/05c_final_map.ipynb](notebooks/05c_final_map.ipynb)): one with plasma measurements, for the termination shock, and one with magnetic field and particles, which also reaches interstellar space. For each day: if B says interstellar, that is the label; otherwise A's label is used, or B's if A has none.

The margin was small in the final three-region setup (ARI 0.822 for K-Means, 0.804 for GMM). I kept K-Means because it gave the same answer with every random seed.

![What the algorithm found, without labels](reports/figures/results_unsupervised_map.png)

- **Solar wind:** fast (about 440 km/s), with few fast particles.
- **Heliosheath:** slow (about 150 km/s), with flow turned sideways and many more particles.
- **Interstellar space:** a much stronger magnetic field (about 0.6 nT against 0.1 nT).

![Checking against NASA's crossing dates](reports/figures/results_validation_map.png)

- **97.6% of labelled days are correct**, with an Adjusted Rand Index (ARI) of 0.925 (1 is perfect).
- **Share of each region found:** solar wind 97.1%, heliosheath 98.3%, interstellar 100%.
- **Errors:** 276 days, explained [below](#why-are-there-dots-of-one-colour-inside-another).
- **Not covered:** a third of the calendar has no label (data gaps, planet flybys, the inner heliosphere without plasma data, and everything after March 2022).

#### Why are there dots of one colour inside another?

They are days the algorithm put in the wrong region. K-Means does not know the date: it judges each day alone, by its measurements, so it cannot see that all the neighbouring days belong to another region. In the plots, the height of a dot is a 27-day average but its colour comes from that single day, so an unusual day can sit on a normal-looking curve.

| Dots | Days | When | Why |
|---|---|---|---|
| Heliosheath inside solar wind | 189 | 2003-2007 | Fewer than 6 valid hours of plasma data, so model A cannot label them and model B decides without the speed. Fast protons were already rising before the termination shock, as in the heliosheath. |
| Interstellar inside heliosheath | 49 | 2008-2018 | Magnetic field about 4 times stronger than usual there. 37 of them fall in the 10 weeks before the heliopause. |
| Interstellar inside solar wind | 27 | 1985-1993 | Magnetic field about 4 times stronger than usual there, pointing in a similar direction to the interstellar one. |
| Heliosheath inside solar wind | 8 | September 1977 | Very high particle fluxes, and hotter plasma, just after launch. |
| Solar wind inside heliosheath | 3 | August 2008 | Flow angles with the opposite sign to the usual heliosheath ones. |

Some interstellar dots come from the way the two models are combined: in 38 of those 76 days model A had the right label, but B has priority when it says interstellar.

![How the results improved](reports/figures/results_experiment_journey.png)

- **The right features matter:** speed and temperature alone separate the two sides of the termination shock.
- **Feature scaling changed the result significantly:** in the three-region experiment, ARI went from 0.20 to 0.69 by changing only the scaler. That 0.69 solution has only two groups, and the final model uses a different setup.
- **Defining the population matters:** removing the inner heliosphere (below 15 AU) made interstellar space separable.
- **Choosing a model without labels:** internal scores work when they show a clear peak (plasma experiment) and give a warning when they are flat (three-region experiment). DBSCAN chosen by silhouette score is unreliable.
- **Limitations:** the features, the scaler and the 15 AU threshold were chosen with the crossing dates in view, so these scores are optimistic.

![The clusters and the true regions in two dimensions](reports/figures/results_feature_space.png)

*Each dot is one day. Left: groups found by the algorithm. Right: true regions.*

- **Scope decision:** Supervised classification was not done: K-Means already separates solar wind and heliosheath without labels (ARI ~1.0), and a valid temporal train/test split is not possible (there is only one termination shock crossing, so any split by time leaves the training or the test set without either solar wind or heliosheath).

## Next steps (not addressed in this project)

These are possible follow-ups, outside the goal of this project.

- **Linear regression as a physical check (nice to have):** fit log10 density and log10 field strength against log10 distance in the solar wind, and compare the slopes with theory (about -2 for density, about -1 for the field). It would quantify why density acted as a distance proxy in the clustering.
- **Error analysis of misassigned days:** the [table of errors](#why-are-there-dots-of-one-colour-inside-another) is a first look. The next step is to check how a model would have predicted them, e.g. whether their values follow the trend of their true region or of the region they were assigned to, to tell model errors from genuine transition days.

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

# Download the raw files into data/raw/ (about 130 MB)
python src/download.py

# Clean them into data/processed/voyager2_daily.parquet
python -m src.clean

# Launch Jupyter
jupyter notebook
```

Run the notebooks in `notebooks/` in order, from `01` to `05c`.

## Project structure

```
voyager-heliosphere-clustering/
├── data/
│   ├── raw/            # Downloaded data (not committed)
│   └── processed/      # Cleaned data (not committed)
├── docs/
│   └── experiments.md  # Design of the clustering experiments
├── notebooks/          # EDA and experiments (01_eda.ipynb, ...)
├── reports/
│   └── figures/        # Plots for the README and the article
├── src/
│   ├── download.py     # Data download
│   ├── clean.py        # Data cleaning
│   ├── features.py     # Feature engineering
│   ├── clustering.py   # Clustering models and evaluation
│   ├── plotting.py     # Cluster and region colours for plots
│   └── final_map.py    # Final three-region map
├── requirements.txt
└── README.md
```

## Author

**Author:** Diego Guerra. I designed the project, made the analysis decisions, supervised every step and wrote the conclusions. Claude (Anthropic) was used as an AI coding assistant to help write and review code and notebooks.

## References

- NASA SPDF COHOWeb: https://omniweb.gsfc.nasa.gov/coho/
- Richardson, J. D. et al. (2008). Cool heliosheath plasma and deceleration of the upstream solar wind at the termination shock. *Nature*, 454, 63–66.
- Gurnett, D. A. & Kurth, W. S. (2019). Plasma densities near and beyond the heliopause from the Voyager 1 and 2 plasma wave instruments. *Nature Astronomy*, 3, 1024–1028.
- Richardson, J. D. et al. (2019). Voyager 2 plasma observations of the heliopause and interstellar medium. *Nature Astronomy*, 3, 1019–1023.
- Burlaga, L. F. et al. (2019). Magnetic field and particle measurements made by Voyager 2 at and near the heliopause. *Nature Astronomy*, 3, 1007–1012.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
