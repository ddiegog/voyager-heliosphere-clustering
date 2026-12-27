"""Fit and evaluate the clustering models of Phase 5.

Every ``fit_*`` function takes an already scaled matrix and returns one integer
label per row. Clusters are numbered by size (0 is the largest), so colours and
tables stay comparable between runs. DBSCAN noise keeps the label ``-1``.

Region labels appear only in :func:`evaluate`, and only for ARI, NMI and the
contingency table. They are never used to fit a model or choose a setting.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

RANDOM_STATE = 42
NOISE = -1
# DBSCAN radii, as multiples of the k-distance elbow.
EPS_FACTORS = (0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5)
# How each algorithm is chosen without labels: (metric, "max" or "min").
SELECTION_RULE = {"K-Means": ("silhouette", "max"), "GMM": ("BIC", "min"),
                  "DBSCAN": ("silhouette", "max")}


class Evaluation(NamedTuple):
    metrics: dict[str, float]
    contingency: pd.DataFrame   # clusters (rows) x true regions (columns)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters so that 0 is the largest. Noise stays ``-1``."""
    labels = np.asarray(labels)
    sizes = pd.Series(labels[labels != NOISE]).value_counts()
    mapping = {old: new for new, old in enumerate(sizes.index)}
    return np.array([mapping.get(label, NOISE) for label in labels])


def fit_kmeans(X_scaled, k: int, random_state: int = RANDOM_STATE, n_init: int = 20):
    """K-Means with k-means++ starts. Return ``(labels, model)``."""
    model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=random_state)
    return relabel_by_size(model.fit_predict(X_scaled)), model


def fit_gmm(X_scaled, k: int, covariance_type: str = "full",
            random_state: int = RANDOM_STATE, n_init: int = 5):
    """Gaussian mixture. Return ``(labels, model)``.

    ``model.bic(X_scaled)``, ``model.aic(X_scaled)`` and
    ``model.predict_proba(X_scaled)`` are available on the returned model.
    """
    model = GaussianMixture(n_components=k, covariance_type=covariance_type,
                            n_init=n_init, max_iter=500, random_state=random_state)
    return relabel_by_size(model.fit_predict(X_scaled)), model


def fit_dbscan(X_scaled, eps: float, min_samples: int):
    """DBSCAN. Return ``(labels, model)``; noise points are labelled ``-1``."""
    model = DBSCAN(eps=eps, min_samples=min_samples)
    return relabel_by_size(model.fit_predict(X_scaled)), model


def k_distances(X_scaled, k: int) -> np.ndarray:
    """Sorted distance from each point to its k-th neighbour, itself included.

    Counting the point itself matches DBSCAN's ``min_samples``: a point is a
    core point exactly when this distance (with k = min_samples) is <= eps.
    """
    distances, _ = NearestNeighbors(n_neighbors=k).fit(X_scaled).kneighbors(X_scaled)
    return np.sort(distances[:, -1])


def knee_index(values) -> int:
    """Index of the elbow of a monotonic curve.

    Both axes are rescaled to 0-1 and the point farthest from the straight line
    joining the two ends is returned (the idea behind the "kneedle" method).
    """
    y = np.asarray(values, dtype=float)
    x = np.linspace(0, 1, len(y))
    y = (y - y[0]) / (y[-1] - y[0])
    return int(np.argmax(np.abs(y - x)))


def internal_metrics(labels, X_scaled) -> dict[str, float]:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz, without noise points.

    All three need at least two clusters; otherwise they are NaN.
    """
    labels = np.asarray(labels)
    keep = labels != NOISE
    n_clusters = len(np.unique(labels[keep]))
    if not 2 <= n_clusters < keep.sum():
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    X, y = np.asarray(X_scaled)[keep], labels[keep]
    return {
        "silhouette": silhouette_score(X, y),                # higher is better
        "davies_bouldin": davies_bouldin_score(X, y),        # lower is better
        "calinski_harabasz": calinski_harabasz_score(X, y),  # higher is better
    }


def evaluate(labels, X_scaled, regions) -> Evaluation:
    """Internal metrics, agreement with the true regions and contingency table.

    Noise is left out of the internal metrics. ARI, NMI and the contingency
    table use every day, with noise counted as one extra group, so a model
    cannot improve its score by refusing to label difficult days.
    """
    labels = np.asarray(labels)
    regions = pd.Series(np.asarray(regions), name="region")
    metrics = {
        "n_clusters": len(np.unique(labels[labels != NOISE])),
        "noise_pct": 100 * np.mean(labels == NOISE),
        **internal_metrics(labels, X_scaled),
        "ARI": adjusted_rand_score(regions, labels),
        "NMI": normalized_mutual_info_score(regions, labels),
    }
    contingency = pd.crosstab(pd.Series(labels, name="cluster"), regions)
    order = [r for r in ("solar_wind", "heliosheath", "interstellar") if r in contingency]
    return Evaluation(metrics, contingency[order].rename(index={NOISE: "noise"}))


class Protocol(NamedTuple):
    grid: pd.DataFrame                          # one row per configuration
    labels: dict[tuple[str, str], np.ndarray]   # keyed by (algorithm, config)


def run_protocol(X_scaled, regions, k_values=(2, 3, 4),
                 covariance_types=("full", "diag", "spherical"), gmm_k: int = 3,
                 gmm_n_init: int = 10, eps_factors=EPS_FACTORS) -> Protocol:
    """Fit the whole grid of K-Means, GMM and DBSCAN configurations on one matrix."""
    labels, rows = {}, []

    def add(algorithm, config, y, **extra):
        labels[algorithm, config] = y
        rows.append({"algorithm": algorithm, "config": config,
                     **evaluate(y, X_scaled, regions).metrics, **extra})

    for k in k_values:
        add("K-Means", f"k={k}", fit_kmeans(X_scaled, k)[0])
    for cov in covariance_types:
        y, model = fit_gmm(X_scaled, gmm_k, cov, n_init=gmm_n_init)
        add("GMM", f"{cov}, k={gmm_k}", y, BIC=model.bic(X_scaled))
    min_samples = 2 * np.shape(X_scaled)[1]
    distances = k_distances(X_scaled, min_samples)
    elbow = distances[knee_index(distances)]
    for factor in eps_factors:
        add("DBSCAN", f"{factor}x elbow (eps={factor * elbow:.2f})",
            fit_dbscan(X_scaled, factor * elbow, min_samples)[0])
    return Protocol(pd.DataFrame(rows), labels)


def select_internal(grid: pd.DataFrame) -> dict[str, pd.Series]:
    """The row chosen for each algorithm by its internal metric (no labels)."""
    chosen = {}
    for algorithm, (metric, direction) in SELECTION_RULE.items():
        group = grid[grid.algorithm == algorithm]
        if group.empty:   # the algorithm was left out of this run
            continue
        chosen[algorithm] = group.loc[getattr(group[metric], f"idx{direction}")()]
    return chosen


def best_cluster_for(labels, regions, region: str) -> dict[str, float]:
    """The cluster that matches one region best (highest F1). Validation only.

    ``recall`` is the share of the region's days inside that cluster and
    ``precision`` the share of the cluster that belongs to the region.
    """
    labels, truth = np.asarray(labels), np.asarray(regions) == region
    best = {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    for cluster in np.unique(labels[labels != NOISE]):
        inside = labels == cluster
        hits = np.sum(inside & truth)
        if not hits:
            continue
        recall, precision = hits / truth.sum(), hits / inside.sum()
        f1 = 2 * recall * precision / (recall + precision)
        if f1 > best["f1"]:
            best = {"recall": recall, "precision": precision, "f1": f1}
    return best
