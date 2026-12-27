# Clustering experiments

Two experiments test whether clustering can recover the heliosphere's regions without being told where they are.

**Status: run in [`notebooks/05_clustering.ipynb`](../notebooks/05_clustering.ipynb).** The variants are defined in [`src/features.py`](../src/features.py) and checked in [`notebooks/04_features.ipynb`](../notebooks/04_features.ipynb). The evidence behind the choices is in [`notebooks/03_eda.ipynb`](../notebooks/03_eda.ipynb).

## At a glance

| | Experiment A | Experiment B |
|---|---|---|
| Question | Can the termination shock be found with plasma, field and particles? | Can all three regions be found without plasma? |
| Period | 1977 to 2018-11-04 (end of plasma data) | 1977 to 2022-03-31 (end of particle data) |
| Instruments | Plasma, magnetic field, particles | Magnetic field, particles |
| Features | 10 | 7 |
| Days with every feature | 9,191 | 11,831 |
| &nbsp;&nbsp;Solar wind | 7,262 | 8,004 |
| &nbsp;&nbsp;Heliosheath | 1,929 | 3,115 |
| &nbsp;&nbsp;Interstellar | 0 | 712 |

One row is one day. These counts include planet encounter days; `build_matrix` excludes them by default, giving 9,087 days for A and 11,708 for B. Experiment A has no interstellar days, so it is a two-region problem.

## Variants used for clustering

Decided from the Phase 4 results. The feature tables below describe the full sets.

| Variant | Features |
|---|---|
| `A_core` | `A_full` without `log10_n_p` and `b_fluct_rel` (8 features) |
| `B_core` | `B_full` without `b_fluct_rel` (6 features, same as `B_no_fluct`) |

`A_full` and `A_minimal` are kept as references.

## Phase 5b: scaling and population

[`notebooks/05b_scaling.ipynb`](../notebooks/05b_scaling.ipynb) compared scalings, a feature change and a distance cut. Its recommendation was made **with the region labels**, so its scores are optimistic:

- **Experiment B:** `B_core_dir` (`bt` and `bn` divided by |B|), `RobustScaler`, days at 15 AU or more, K-Means or GMM.
- **Experiment A:** `StandardScaler` did best.

## Experiment A: features

| Feature | Meaning | Why it is included |
|---|---|---|
| `v_flow` | Plasma bulk speed | Largest gap between wind and sheath (median 437 vs 149 km/s) |
| `theta` | Flow elevation angle | Flow turns away from radial in the sheath |
| `phi` | Flow azimuth angle | Sharp step at the termination shock; keeps growing with distance in the sheath |
| `log10_t_p` | Proton temperature | Hotter in the sheath |
| `log10_n_p` | Proton density | Physically central, but follows distance in the wind (Spearman -0.90) |
| `log10_b_avg` | Field strength | Barely separates these two regions; kept to compare with B |
| `b_fluct_rel` | Relative field fluctuation | Lower in the sheath |
| `log10_lecp_2` | Protons, 3.0-17.3 MeV | Higher in the sheath |
| `log10_crs_1` | Protons, 3.0-4.6 MeV | Higher in the sheath |
| `log10_crs_17` | Protons, 344-479 MeV | Cosmic ray level; partly follows solar cycle and distance |

## Experiment B: features

| Feature | Meaning | Why it is included |
|---|---|---|
| `log10_b_avg` | Field strength | Stronger in interstellar space |
| `b_fluct_rel` | Relative field fluctuation | Near zero in the smooth interstellar field |
| `bt` | Field, tangential component | Median -0.46 nT in interstellar space, near 0 elsewhere |
| `bn` | Field, normal component | Median +0.27 nT in interstellar space, near 0 elsewhere |
| `log10_lecp_2` | Protons, 3.0-17.3 MeV | Drops at the heliopause |
| `log10_crs_1` | Protons, 3.0-4.6 MeV | Drops at the heliopause |
| `log10_crs_17` | Protons, 344-479 MeV | Steps up at the heliopause; partly follows distance |

## Left out of both

| Feature | Why |
|---|---|
| `dist_au`, `hg_lat`, `hg_lon`, time | They give away the answer |
| `region` | It is the answer (validation only) |
| `br` | Almost the same median in all regions |
| `b_fluct` | Scales with field strength and distance; `b_fluct_rel` replaces it |
| `log10_lecp_1` | 90% missing in the heliosheath |
| `log10_lecp_3`, other `crs_*` | Near-copies of each other or of a channel already kept |

## Plan

- **Algorithms:** K-Means, Gaussian Mixture Models and DBSCAN.
- **Scaling:** clustering uses `RobustScaler` features; PCA is only for plotting. The Phase 4 PCA check favoured `StandardScaler`, which has not been compared in the clustering. Extreme days are often a region that differs from the others, so they are not removed.
- **Ablations:** repeat A without `log10_n_p`, `log10_crs_17` or `b_fluct_rel`, and with only `v_flow` and `log10_t_p`; repeat B without `log10_crs_17` or `b_fluct_rel`.
- **Validation:** compare clusters with the regions defined by the crossing dates (termination shock 2007-08-30, heliopause 2018-11-05) using the Adjusted Rand Index and a contingency table.

## Limitations

- Features were chosen while looking at the region labels, so validation scores will be optimistic.
- Neighbouring days are strongly correlated. Any supervised model must be split by time, not randomly.
- `b_fluct_rel` is coarse in weak fields, with many exact zeros and a few physically impossible negative values.
- Only days with every feature present are used, so gaps shrink the dataset.
